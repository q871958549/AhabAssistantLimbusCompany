import sys
import time

from PySide6.QtCore import QT_TRANSLATE_NOOP, QTimer
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import QApplication, QHBoxLayout, QTextEdit, QVBoxLayout, QWidget
from qfluentwidgets import (
    CheckBox,
    ComboBox,
    PopUpAniStackedWidget,
    PushButton,
    SpinBox,
    TextEdit,
    TransparentToolButton,
    setCustomStyleSheet,
)

from app import mediator, page_name_and_index, task_check_box, toggle_button_group
from app.base_combination import CheckBoxWithButton
from app.base_tools import BaseLabel, BaseSettingLayout, NormalTextButton, ToSettingButton
from app.common.ui_config import get_log_text_edit_qss
from app.language_manager import LanguageManager
from app.page_card import (
    PageDailyTask,
    PageGetPrize,
    PageLunacyToEnkephalin,
    PageMirror,
    PageSetWindows,
)
from app.team_setting_card import TeamSettingCard
from app.widget.after_completion_selector import (
    AfterCompletionActionEditor as AfterCompletionActionEditor,
)
from app.widget.after_completion_selector import (
    AfterCompletionSelector as AfterCompletionSelector,
)
from app.widget.emergency_stop_bar import EmergencyStopOverlay, to_qt_key_sequence
from module.automation import auto
from module.config import TeamSetting, cfg
from module.game_and_screen import screen
from module.hotkey_listener import ExactGlobalHotKeys
from module.logger import log
from module.logger.my_log import ui_log_dispatcher
from module.platform_compat import IS_WINDOWS
from tasks.base.script_task_scheme import my_script_task
from utils.utils import check_hard_mirror_time


class FarmingInterface(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent=parent)
        # objectName 由 addSubInterface 设置，这里不需要设置
        self.hbox_layout = QHBoxLayout(self)
        self.hbox_layout_left = QVBoxLayout()
        self.hbox_layout_center = QVBoxLayout()
        self.hbox_layout_right = QVBoxLayout()
        self.hbox_layout.addLayout(self.hbox_layout_left, stretch=3)
        self.hbox_layout.addLayout(self.hbox_layout_center, stretch=4)
        self.hbox_layout.addLayout(self.hbox_layout_right, stretch=3)

        """
        self.setWidget(self.scroll_widget)
        self.setWidgetResizable(True)
        self.setViewportMargins(0, 0, 0, 5)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)"""

        self.interface_left = FarmingInterfaceLeft()
        self.interface_center = FarmingInterfaceCenter()
        self.interface_right = FarmingInterfaceRight()
        self.listener = None
        self.hbox_layout_left.addWidget(self.interface_left)
        self.hbox_layout_center.addWidget(self.interface_center)
        self.hbox_layout_right.addWidget(self.interface_right)
        # self.setStyleSheet("border: 1px solid black;")
        # 启动快捷键监听

        self._listener_start()
        mediator.hotkey_listener_stop_signal.connect(self._listener_stop)
        mediator.hotkey_listener_start_signal.connect(self._listener_start)

    def _listener_stop(self):
        if self.listener:
            self.listener.stop()
            self.listener = None

    def _listener_start(self):
        self._listener_stop()
        try:
            self.listener = ExactGlobalHotKeys(
                {
                    cfg.shutdown_hotkey: self.my_stop_shortcut,
                    cfg.pause_hotkey: self.my_pause_and_resume,
                    cfg.resume_hotkey: self.my_pause_and_resume,
                }
            )
            self.listener.start()
        except ValueError:
            self.listener = None
            log.error("快捷键监听启动失败，请确认设置的快捷键格式有效")

    def my_stop_shortcut(self):
        mediator.link_start.emit()

    def my_pause_and_resume(self):
        mediator.pause_resume.emit()

    def resizeEvent(self, event):
        super().resizeEvent(event)


class FarmingInterfaceLeft(QWidget):
    _STOP_SYNC_WAIT_MS = 200
    _STOP_POLL_INTERVAL_MS = 100
    _STOP_UI_TIMEOUT_SECONDS = 5.0
    _SIMULATOR_CLEANUP_RETRIES = 3

    _STOP_BUTTON_RUNNING_QSS = """
        PushButton {
            background-color: #DC2626;
            color: #FFFFFF;
            border: 1px solid #F87171;
            border-radius: 6px;
            font-weight: 700;
        }
        PushButton:hover {
            background-color: #EF4444;
            border: 1px solid #FCA5A5;
        }
        PushButton:pressed {
            background-color: #B91C1C;
        }
    """
    _STOP_BUTTON_STOPPING_QSS = """
        PushButton {
            background-color: rgba(153, 27, 27, 210);
            color: rgba(255, 255, 255, 200);
            border: 1px solid rgba(248, 113, 113, 110);
            border-radius: 6px;
            font-weight: 600;
        }
    """
    _PAUSE_BUTTON_PAUSED_QSS = """
        PushButton {
            background-color: rgba(245, 158, 11, 48);
            color: #FDE68A;
            border: 1px solid rgba(245, 158, 11, 185);
            border-radius: 6px;
            font-weight: 600;
        }
        PushButton:hover {
            background-color: rgba(245, 158, 11, 76);
        }
    """

    def __init__(self, parent=None):
        super().__init__(parent=parent)

        self.setObjectName("FarmingInterfaceLeft")

        self.my_script = None
        self._stopping = False
        self._stop_thread_was_running = False
        self._stop_started_monotonic = 0.0
        self._stop_poll_timer = QTimer(self)
        self._stop_poll_timer.setInterval(self._STOP_POLL_INTERVAL_MS)
        self._stop_poll_timer.timeout.connect(self._poll_script_stop)

        self.__init_widget()
        self.__init_card()
        self.__init_layout()

        self.connect_mediator()

        LanguageManager().register_component(self)

    def __init_widget(self):
        self.hbox_layout = QVBoxLayout(self)
        self.setting_layout = QVBoxLayout()
        self.setting_options = QVBoxLayout()
        self.setting_options.setSpacing(10)

        self.setting_box = BaseSettingLayout()
        self.setting_box.setLayout(self.setting_layout)

    def __init_card(self):
        self.set_windows = CheckBoxWithButton(
            "set_windows",
            QT_TRANSLATE_NOOP("CheckBoxWithButton", "窗口设置"),
            None,
            "set_windows",
        )
        self.set_windows.set_box_enabled(False)

        self.daily_task = CheckBoxWithButton(
            "daily_task",
            QT_TRANSLATE_NOOP("CheckBoxWithButton", "日常任务"),
            None,
            "daily_task",
        )

        self.get_reward = CheckBoxWithButton(
            "get_reward",
            QT_TRANSLATE_NOOP("CheckBoxWithButton", "领取奖励"),
            None,
            "get_reward",
        )
        self.buy_enkephalin = CheckBoxWithButton(
            "buy_enkephalin",
            QT_TRANSLATE_NOOP("CheckBoxWithButton", "狂气换体"),
            None,
            "buy_enkephalin",
        )
        self.mirror = CheckBoxWithButton(
            "mirror",
            QT_TRANSLATE_NOOP("CheckBoxWithButton", "坐牢设置"),
            None,
            "mirror",
        )
        self.resonate_with_Ahab = CheckBoxWithButton(
            "resonate_with_Ahab",
            QT_TRANSLATE_NOOP("CheckBoxWithButton", "亚哈共鸣"),
            None,
            "resonate_with_Ahab",
        )

        self.resonate_with_Ahab.button.setEnabled(False)

        self.select_all = NormalTextButton(QT_TRANSLATE_NOOP("NormalTextButton", "全选"), "select_all")
        self.select_all.clicked.connect(self.select_all_function)

        self.clear_all = NormalTextButton(QT_TRANSLATE_NOOP("NormalTextButton", "清空"), "clear_all")
        self.clear_all.clicked.connect(self.clear_all_function)

        self.then = BaseLabel(QT_TRANSLATE_NOOP("BaseLabel", "之后"))

        self.after_completion_selector = AfterCompletionSelector(self)
        self.link_start_button = NormalTextButton("Link Start!", "link_start", 0)
        self.link_start_button.clicked.connect(self.start_and_stop_tasks)
        self.link_start_button.button.setMinimumSize(130, 70)
        self.pause_resume_button = NormalTextButton(QT_TRANSLATE_NOOP("NormalTextButton", "暂停"), "pause_resume", 0)
        self.pause_resume_button.clicked.connect(self.pause_or_resume_tasks)
        self.pause_resume_button.button.setMinimumSize(90, 70)
        self.pause_resume_button.setVisible(False)
        scale_factor = QApplication.primaryScreen().logicalDotsPerInch() / 96  # Windows 标准 DPI 是 96
        font_size = min(14, int(14 / scale_factor))
        # 创建字体对象并设置大小
        font = self.link_start_button.button.font()  # 获取当前字体
        font.setPointSize(font_size)  # 设置字体大小（单位：点）
        self.link_start_button.button.setFont(font)  # 应用新字体
        self.pause_resume_button.button.setFont(font)

    def __init_layout(self):
        self.setting_options.addWidget(self.set_windows)
        self.setting_options.addWidget(self.buy_enkephalin)
        self.setting_options.addWidget(self.daily_task)
        self.setting_options.addWidget(self.get_reward)
        self.setting_options.addWidget(self.mirror)
        self.setting_options.addWidget(self.resonate_with_Ahab)
        self.setting_layout.addLayout(self.setting_options)

        self.hbox_button = QHBoxLayout()
        self.hbox_button.addWidget(self.select_all)
        self.hbox_button.addWidget(self.clear_all)

        self.setting_layout.addLayout(self.hbox_button)

        self.hbox_layout.addWidget(self.setting_box)
        self.hbox_layout.addWidget(self.then)
        self.hbox_layout.addWidget(self.after_completion_selector)
        self.action_button_layout = QHBoxLayout()
        self.action_button_layout.addWidget(self.link_start_button)
        self.action_button_layout.addWidget(self.pause_resume_button)
        self.hbox_layout.addLayout(self.action_button_layout)

    @staticmethod
    def select_all_function():
        for check_box in task_check_box[:5]:
            check_box.setChecked(True)

    @staticmethod
    def clear_all_function():
        for check_box in task_check_box[1:5]:
            check_box.setChecked(False)

    def stop_AALC(self):
        log.debug("即将关闭AALC")
        self.hide_emergency_stop_overlay(close=True)
        try:
            self.after_completion_selector._hide_editor()
        except Exception:
            pass
        sys.exit(0)

    def check_setting(self):
        # 检测是否有未保存的镜牢队伍设置
        if self.parent().parent().findChild(TeamSettingCard):
            list(self.parent().parent().parent().pivot.items.values())[-1].click()
            mediator.save_warning.emit()
            return False

        if cfg.mirror:
            # 判断是否启用了自动切换困牢
            if cfg.auto_hard_mirror:
                from datetime import datetime

                if cfg.last_auto_change == 1715990400:
                    cfg.set_value("last_auto_change", datetime.now().timestamp())
                    cfg.flush()
                if check_hard_mirror_time():
                    log.info("识别到新的困牢周期，自动切换困难镜牢，设置困牢次数为3")
                    cfg.set_value("last_auto_change", datetime.now().timestamp())
                    cfg.set_value("hard_mirror", True)
                    cfg.set_value("hard_mirror_chance", 3)
                    cfg.flush()
                # 自动切换到困难模式时，同步保留困难模式开关状态
                if cfg.hard_mirror_chance > 0:
                    cfg.set_value("hard_mirror", True)
                    log.debug(f"困难镜牢模式启用中，剩余次数：{cfg.hard_mirror_chance}")

            # 检查队伍配置状况
            teams_be_select = sum(1 for team in cfg.teams_be_select if team)
            if teams_be_select != cfg.teams_be_select_num:
                cfg.normalize_and_sync_team_state()
                cfg.flush()

            if cfg.teams_be_select_num == 0:
                message = self.tr("没有启用任何队伍，请选择一个队伍进行镜牢任务")
                mediator.warning.emit(message)
                return False

            # 检测是否有未配置角色选择的队伍
            teams_be_select = cfg.get_value("teams_be_select")
            for index in (i for i, t in enumerate(teams_be_select) if t is True):
                team_setting: TeamSetting = cfg.config.teams[f"{index + 1}"]
                if team_setting.sinners_be_select == 0:
                    message = self.tr("存在未配置角色选择的队伍：TEAM_{0}")
                    mediator.warning.emit(message.format(index + 1))
                    return False

            # 检测配置的队伍能否顺利执行
            useful = False
            hard = bool(cfg.hard_mirror)
            teams_be_select = cfg.get_value("teams_be_select")
            for index in (i for i, t in enumerate(teams_be_select) if t is True):
                team_setting: TeamSetting = cfg.config.teams[f"{index + 1}"]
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
                if hard:
                    message = self.tr("启用了困牢，但是无可用于困牢的队伍")
                else:
                    message = self.tr("启用了普牢，但是无可用于普牢的队伍")
                mediator.warning.emit(message)
                return False

        if cfg.daily_task is False and cfg.get_reward is False and cfg.buy_enkephalin is False and cfg.mirror is False:
            mediator.tasks_warning.emit()
            return False

    @staticmethod
    def _tr_text(obj, text: str) -> str:
        tr = getattr(obj, "tr", None)
        return tr(text) if callable(tr) else text

    def _set_link_start_visual_state(self, state: str) -> None:
        button_wrap = getattr(self, "link_start_button", None)
        if button_wrap is None:
            return
        hint = to_qt_key_sequence(getattr(cfg, "shutdown_hotkey", "<ctrl>+q"))
        hint_suffix = f" ({hint})" if hint else ""
        inner_btn = getattr(button_wrap, "button", None)

        if state == "running":
            button_wrap.set_text("S t o p !")
            if inner_btn is not None:
                inner_btn.setEnabled(True)
                setCustomStyleSheet(
                    inner_btn,
                    FarmingInterfaceLeft._STOP_BUTTON_RUNNING_QSS,
                    FarmingInterfaceLeft._STOP_BUTTON_RUNNING_QSS,
                )
                inner_btn.setToolTip(
                    FarmingInterfaceLeft._tr_text(self, "立即停止当前运行的脚本") + hint_suffix
                )
        elif state == "stopping":
            button_wrap.set_text(FarmingInterfaceLeft._tr_text(self, "停止中..."))
            if inner_btn is not None:
                inner_btn.setEnabled(False)
                setCustomStyleSheet(
                    inner_btn,
                    FarmingInterfaceLeft._STOP_BUTTON_STOPPING_QSS,
                    FarmingInterfaceLeft._STOP_BUTTON_STOPPING_QSS,
                )
                inner_btn.setToolTip(
                    FarmingInterfaceLeft._tr_text(self, "正在安全停止脚本并释放输入，请稍候...")
                )
        else:
            button_wrap.set_text("Link Start!")
            if inner_btn is not None:
                inner_btn.setEnabled(True)
                setCustomStyleSheet(inner_btn, "", "")
                inner_btn.setToolTip(FarmingInterfaceLeft._tr_text(self, "开始执行已勾选的任务"))

    def _set_pause_button_visual_state(self, paused: bool, enabled: bool = True) -> None:
        button_wrap = getattr(self, "pause_resume_button", None)
        if button_wrap is None:
            return
        inner_btn = getattr(button_wrap, "button", None)
        if inner_btn is not None:
            inner_btn.setEnabled(enabled)
            if paused and enabled:
                setCustomStyleSheet(
                    inner_btn,
                    FarmingInterfaceLeft._PAUSE_BUTTON_PAUSED_QSS,
                    FarmingInterfaceLeft._PAUSE_BUTTON_PAUSED_QSS,
                )
            else:
                setCustomStyleSheet(inner_btn, "", "")

    def _cleanup_after_manual_stop(self, thread_was_running: bool) -> None:
        if thread_was_running:
            auto.clear_img_cache()
        if cfg.simulator is False:
            if cfg.set_reduce_miscontact:
                # 手动停止时仍需恢复游戏窗口，但这里不再要求抢前台。
                screen.reset_win(activate=False)
            return

        if cfg.simulator_type == 0 and IS_WINDOWS:
            from module.automation.input_handlers.simulator.mumu_control import (
                MumuControl,
            )

            cleaner = MumuControl.clean_connect
        else:
            from module.automation.input_handlers.simulator.simulator_control import (
                SimulatorControl,
            )

            cleaner = SimulatorControl.clean_connect

        retries = getattr(self, "_SIMULATOR_CLEANUP_RETRIES", FarmingInterfaceLeft._SIMULATOR_CLEANUP_RETRIES)
        for attempt in range(1, retries + 1):
            try:
                cleaner()
                return
            except Exception as exc:
                if attempt >= retries:
                    log.warning(f"急停清理模拟器连接失败，已跳过避免界面卡死: {exc}")

    def _finalize_stop_ui(self, manual_stop: bool, thread_was_running: bool = False) -> None:
        poll_timer = getattr(self, "_stop_poll_timer", None)
        if poll_timer is not None and poll_timer.isActive():
            poll_timer.stop()

        self._stopping = False
        self._stop_thread_was_running = False
        self._stop_started_monotonic = 0.0

        self.hide_emergency_stop_overlay()
        if manual_stop:
            FarmingInterfaceLeft._cleanup_after_manual_stop(self, thread_was_running)

        FarmingInterfaceLeft._set_link_start_visual_state(self, "idle")
        self._enable_setting(self.parent())
        self.reset_pause_resume_button()
        mediator.refresh_teams_order.emit()
        mediator.mirror_bar_kill_signal.emit()

    def _poll_script_stop(self) -> None:
        if not getattr(self, "_stopping", False):
            poll_timer = getattr(self, "_stop_poll_timer", None)
            if poll_timer is not None and poll_timer.isActive():
                poll_timer.stop()
            return

        still_running = self.my_script is not None and self.my_script.isRunning()
        if not still_running:
            FarmingInterfaceLeft._finalize_stop_ui(
                self,
                manual_stop=True,
                thread_was_running=getattr(self, "_stop_thread_was_running", True),
            )
            return

        nudge = getattr(self.my_script, "nudge_stop", None)
        if callable(nudge):
            nudge()

        started_at = getattr(self, "_stop_started_monotonic", 0.0)
        if started_at > 0 and time.monotonic() - started_at >= self._STOP_UI_TIMEOUT_SECONDS:
            log.warning("等待脚本线程退出超时，已先行恢复界面交互（后续游戏输入已拦截）")
            FarmingInterfaceLeft._finalize_stop_ui(
                self,
                manual_stop=True,
                thread_was_running=getattr(self, "_stop_thread_was_running", True),
            )

    def start_and_stop_tasks(self):
        # 正在急停收尾期间再次触发，仅补发急停信号，不重复切换状态
        if getattr(self, "_stopping", False):
            nudge = getattr(self.my_script, "nudge_stop", None)
            if callable(nudge):
                nudge()
            return

        # 设置按下启动与停止按钮时，其他模块的启用与停用
        current_text = self.link_start_button.get_text()
        if current_text == "Link Start!":
            # 启动前检查设置，防呆
            if self.check_setting() is False:
                return
            self._stopping = False
            FarmingInterfaceLeft._set_link_start_visual_state(self, "running")
            self.sync_pause_resume_button()
            self._disable_setting(self.parent())
            self.create_and_start_script()
        else:
            self._stopping = True
            thread_was_running = self.my_script is not None and self.my_script.isRunning()
            self._stop_thread_was_running = thread_was_running
            self._stop_started_monotonic = time.monotonic()

            FarmingInterfaceLeft._set_link_start_visual_state(self, "stopping")
            FarmingInterfaceLeft._set_pause_button_visual_state(self, paused=False, enabled=False)
            sync_overlay = getattr(self, "_sync_emergency_stop_overlay", None)
            if callable(sync_overlay):
                sync_overlay(paused=False, stopping=True)

            self.stop_script()
            still_running = self.my_script is not None and self.my_script.isRunning()
            if not still_running:
                FarmingInterfaceLeft._finalize_stop_ui(
                    self,
                    manual_stop=True,
                    thread_was_running=thread_was_running,
                )
            else:
                poll_timer = getattr(self, "_stop_poll_timer", None)
                if poll_timer is not None and not poll_timer.isActive():
                    poll_timer.start()

    def start_tasks_from_command(self):
        """Start a command/scheduled task without toggling a running task to stop."""
        if getattr(self, "_stopping", False):
            log.warning("收到命令行或定时启动请求，但脚本正在急停收尾，本次启动请求已安全跳过")
            return
        if self.my_script is not None and self.my_script.isRunning():
            log.warning("收到命令行或定时启动请求，但已有脚本正在运行，本次启动请求已安全跳过")
            return
        if self.link_start_button.get_text() != "Link Start!":
            log.warning("启动按钮状态与脚本线程不一致，已恢复为空闲状态后继续定时启动")
            self._on_script_finished()
        self.start_and_stop_tasks()

    def _on_script_finished(self):
        if getattr(self, "_stopping", False):
            if self.my_script is None or not self.my_script.isRunning():
                FarmingInterfaceLeft._finalize_stop_ui(
                    self,
                    manual_stop=True,
                    thread_was_running=getattr(self, "_stop_thread_was_running", True),
                )
            return
        if self.my_script is not None and self.my_script.isRunning():
            # 旧脚本退出信号晚于新任务启动到达，安全忽略
            return
        if self.link_start_button.get_text() == "Link Start!":
            return
        # 自然结束只做 UI 收尾；不要复用“手动停止”入口，否则会重复触发窗口清理。
        log.debug("脚本自然结束，执行 UI 收尾，不再重复重置游戏窗口")
        FarmingInterfaceLeft._finalize_stop_ui(self, manual_stop=False, thread_was_running=False)

    def _disable_setting(self, parent):
        if parent is None:
            return
        for child in parent.children():
            # 跳过非 QWidget 类型的子对象（如信号、槽等）
            if not isinstance(child, QWidget):
                continue
            if child.objectName() in ("link_start", "pause_resume"):
                continue
            # 检查是否为目标控件类型
            if isinstance(
                child,
                (
                    ToSettingButton,
                    CheckBox,
                    PushButton,
                    ComboBox,
                    SpinBox,
                    TransparentToolButton,
                ),
            ):
                child.setEnabled(False)
            else:
                # 递归处理子部件的子部件（如布局中的嵌套控件）
                self._disable_setting(child)

    def _enable_setting(self, parent):
        if parent is None:
            return
        for child in parent.children():
            # 跳过非 QWidget 类型的子对象（如信号、槽等）
            if not isinstance(child, QWidget):
                continue
            if child.objectName() == "set_windows":
                continue
            # 检查是否为目标控件类型
            if isinstance(
                child,
                (
                    ToSettingButton,
                    CheckBox,
                    PushButton,
                    ComboBox,
                    SpinBox,
                    TransparentToolButton,
                ),
            ):
                child.setEnabled(True)
            else:
                # 递归处理子部件的子部件（如布局中的嵌套控件）
                self._enable_setting(child)

    def _get_emergency_stop_overlay(self) -> EmergencyStopOverlay:
        overlay = getattr(self, "_emergency_stop_overlay", None)
        if overlay is None:
            hint = to_qt_key_sequence(getattr(cfg, "shutdown_hotkey", "<ctrl>+q"))
            overlay = EmergencyStopOverlay(shortcut_hint=hint)
            overlay.stop_requested.connect(mediator.link_start.emit)
            overlay.pause_toggled.connect(mediator.pause_resume.emit)
            self._emergency_stop_overlay = overlay
        return overlay

    def show_emergency_stop_overlay(self) -> None:
        overlay = self._get_emergency_stop_overlay()
        hint = to_qt_key_sequence(getattr(cfg, "shutdown_hotkey", "<ctrl>+q"))
        overlay.set_shortcut_hint(hint)
        paused = False
        try:
            paused = auto.check_pause()
        except Exception:
            pass
        overlay.show_overlay(paused=paused)

    def hide_emergency_stop_overlay(self, close: bool = False) -> None:
        overlay = getattr(self, "_emergency_stop_overlay", None)
        if overlay is not None:
            overlay.hide_overlay(close=close)
            if close:
                self._emergency_stop_overlay = None

    def _sync_emergency_stop_overlay(self, paused: bool, stopping: bool = False) -> None:
        overlay = getattr(self, "_emergency_stop_overlay", None)
        if overlay is not None:
            overlay.sync_state(paused=paused, stopping=stopping)

    def create_and_start_script(self):
        try:
            msg = "开始进行所有任务"
            log.info(msg)
            ui_log_dispatcher.clear()
            # 启动脚本线程
            self.my_script = my_script_task()
            # 设置脚本线程为守护(当程序被关闭，一起停止)
            self.my_script.daemon = True
            self.my_script.finished.connect(mediator.script_finished.emit)
            self.my_script.start()
            self.show_emergency_stop_overlay()
        except Exception as e:
            log.error(f"启动脚本失败: {e}")
            FarmingInterfaceLeft._finalize_stop_ui(self, manual_stop=False, thread_was_running=False)

    def stop_script(self, wait_ms: int | None = None):
        if wait_ms is None:
            wait_ms = getattr(self, "_STOP_SYNC_WAIT_MS", FarmingInterfaceLeft._STOP_SYNC_WAIT_MS)
        if self.my_script and self.my_script.isRunning():
            log.debug("正在安全终止脚本线程...")
            self.my_script.terminate()
        auto.reset_safety_locks()
        if self.my_script and self.my_script.isRunning() and wait_ms > 0:
            self.my_script.wait(wait_ms)

    def my_stop_shortcut(self):
        if getattr(self, "_stopping", False):
            nudge = getattr(self.my_script, "nudge_stop", None)
            if callable(nudge):
                nudge()
            return
        current_text = self.link_start_button.get_text()
        if current_text != "Link Start!":
            self.start_and_stop_tasks()

    def pause_or_resume_tasks(self):
        if getattr(self, "_stopping", False):
            return
        if self.link_start_button.get_text() == "Link Start!":
            self.reset_pause_resume_button()
            return
        auto.set_pause()
        self.sync_pause_resume_button()

    def sync_pause_resume_button(self):
        if getattr(self, "_stopping", False):
            return
        if self.link_start_button.get_text() == "Link Start!":
            self.reset_pause_resume_button()
            return
        paused = False
        try:
            paused = auto.check_pause()
        except Exception as e:
            log.debug(f"同步暂停状态失败: {e}")
        self.pause_resume_button.set_text(self.tr("继续" if paused else "暂停"))
        self.pause_resume_button.setVisible(True)
        FarmingInterfaceLeft._set_pause_button_visual_state(self, paused=paused, enabled=True)
        self._sync_emergency_stop_overlay(paused)

    def reset_pause_resume_button(self):
        try:
            if auto.check_pause():
                auto.set_pause()
        except Exception as e:
            log.debug(f"重置暂停状态失败: {e}")
        self.pause_resume_button.setVisible(False)
        FarmingInterfaceLeft._set_pause_button_visual_state(self, paused=False, enabled=True)
        self._sync_emergency_stop_overlay(False, stopping=False)

    def connect_mediator(self):
        # 连接所有可能信号
        mediator.link_start.connect(self.my_stop_shortcut)
        mediator.pause_resume.connect(self.pause_or_resume_tasks)
        mediator.kill_signal.connect(self.stop_AALC)
        # 自动任务只能启动，不能切换为停止当前任务。
        mediator.finished_signal.connect(self.start_tasks_from_command)
        mediator.script_finished.connect(self._on_script_finished)

    def retranslateUi(self):
        self.set_windows.retranslateUi()
        self.daily_task.retranslateUi()
        self.get_reward.retranslateUi()
        self.buy_enkephalin.retranslateUi()
        self.mirror.retranslateUi()
        self.resonate_with_Ahab.retranslateUi()

        self.then.retranslateUi()
        self.after_completion_selector.retranslateUi()
        self.select_all.retranslateUi()
        self.clear_all.retranslateUi()
        if getattr(self, "_stopping", False):
            FarmingInterfaceLeft._set_link_start_visual_state(self, "stopping")
        elif self.link_start_button.get_text() != "Link Start!":
            FarmingInterfaceLeft._set_link_start_visual_state(self, "running")
            self.sync_pause_resume_button()
        else:
            FarmingInterfaceLeft._set_link_start_visual_state(self, "idle")
            self.sync_pause_resume_button()
        overlay = getattr(self, "_emergency_stop_overlay", None)
        if overlay is not None:
            overlay.retranslateUi()


class FarmingInterfaceCenter(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent=parent)

        self.setObjectName("FarmingInterfaceCenter")
        self.__init_widget()
        self.__init_card()
        self.__init_layout()
        self.__init_setting()

        self.connect_mediator()

        LanguageManager().register_component(self)

    def __init_widget(self):
        # self.setting_box = CardWidget()
        self.vbox = QVBoxLayout(self)

        self.setting_page = PopUpAniStackedWidget(self)

    def __init_card(self):
        self.set_windows = PageSetWindows(self)
        self.daily_task = PageDailyTask(self)
        self.get_reward = PageGetPrize(self)
        self.buy_enkephalin = PageLunacyToEnkephalin(self)
        self.mirror = PageMirror(self)

    def __init_layout(self):
        self.setting_page.addWidget(self.set_windows)
        self.setting_page.addWidget(self.daily_task)
        self.setting_page.addWidget(self.get_reward)
        self.setting_page.addWidget(self.buy_enkephalin)
        self.setting_page.addWidget(self.mirror)
        self.vbox.addWidget(self.setting_page)
        # self.setting_box.setLayout(self.vbox)

    def __init_setting(self):
        self.setting_page.setCurrentIndex(cfg.get_value("default_page"))
        list(toggle_button_group.items())[cfg.get_value("default_page")][1].setChecked(True)

    def switch_to_page(self, target: str):
        try:
            """切换页面（带越界保护）"""
            page_index = page_name_and_index[target]
            self.setting_page.setCurrentIndex(page_index)  # 当调用 setCurrentIndex 时，StackedWidget 会自动播放过渡动画
            cfg.set_value("default_page", page_index)
        except Exception as e:
            log.error(f"【异常】switch_to_page 出错：{type(e).__name__}:{e}")

    def connect_mediator(self):
        # 连接所有可能信号
        mediator.switch_page.connect(self.switch_to_page)

    def retranslateUi(self):
        self.set_windows.retranslateUi()
        self.daily_task.retranslateUi()
        self.get_reward.retranslateUi()
        self.buy_enkephalin.retranslateUi()
        self.mirror.retranslateUi()


class FarmingInterfaceRight(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent=parent)

        self.__init_widget()
        self.__init_card()
        self.__init_layout()

        self._apply_theme_style()
        self._connect_log_stream()
        self._bootstrap_log_history()

    def __init_widget(self):
        self.main_layout = QVBoxLayout(self)

    def __init_card(self):
        self.scroll_log_edit = TextEdit()
        self.scroll_log_edit.setAutoFormatting(QTextEdit.AutoFormattingFlag.AutoAll)
        self.scroll_log_edit.setReadOnly(True)

    def _apply_theme_style(self):
        light, dark = get_log_text_edit_qss()
        setCustomStyleSheet(self.scroll_log_edit, light, dark)
        self.scroll_log_edit.layer.hide()  # 隐藏指示线

    def __init_layout(self):
        self.main_layout.addWidget(self.scroll_log_edit)

    def _connect_log_stream(self):
        ui_log_dispatcher.new_lines.connect(self._handle_new_lines)
        ui_log_dispatcher.cleared.connect(self._handle_log_cleared)

    def _bootstrap_log_history(self):
        history = ui_log_dispatcher.snapshot()
        if history:
            self._append_lines(history, force_scroll=True)

    def _handle_new_lines(self, lines: list[str]):
        self._append_lines(lines)

    def _append_lines(self, lines: list[str], force_scroll: bool = False):
        if not lines:
            return
        scrollbar = self.scroll_log_edit.verticalScrollBar()
        at_bottom = scrollbar.value() == scrollbar.maximum()
        for line in lines:
            self.scroll_log_edit.append(line)
        if force_scroll or at_bottom:
            self.scroll_log_edit.moveCursor(QTextCursor.End)

    def _handle_log_cleared(self):
        self.scroll_log_edit.clear()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = FarmingInterface()
    w.show()
    app.exec()
