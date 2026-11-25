import sys
import time
from typing import Callable

from PySide6.QtCore import QT_TRANSLATE_NOOP, Qt, QTimer
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import QApplication, QDialog, QTextEdit
from qfluentwidgets import (
    BodyLabel,
    CheckBox,
    ComboBox,
    FlyoutViewBase,
    PopUpAniStackedWidget,
    PrimaryPushButton,
    PushButton,
    TextEdit,
    ToolTipFilter,
    ToolTipPosition,
    TransparentToolButton,
    qconfig,
    setCustomStyleSheet,
)

from app import mediator
from app.base_combination import *
from app.base_tools import *
from app.common.ui_config import get_log_text_edit_qss, set_border_style
from app.language_manager import LanguageManager
from app.page_card import (
    PageDailyTask,
    PageGetPrize,
    PageLunacyToEnkephalin,
    PageMirror,
    PageSetWindows,
)
from app.team_setting_card import TeamSettingCard
from app.widget.emergency_stop_bar import EmergencyStopOverlay, to_qt_key_sequence
from module.after_completion_types import (
    ACTION_EXIT_AALC,
    ACTION_EXIT_EMULATOR,
    ACTION_EXIT_GAME,
    POWER_ACTION_HIBERNATE,
    POWER_ACTION_LOCK,
    POWER_ACTION_NONE,
    POWER_ACTION_SHUTDOWN,
    POWER_ACTION_SLEEP,
    normalize_after_completion_config,
)
from module.automation import auto
from module.config import TeamSetting, cfg
from module.game_and_screen import screen
from module.hotkey_listener import ExactGlobalHotKeys
from module.logger import log
from module.logger.my_log import ui_log_dispatcher
from module.platform_compat import IS_WINDOWS
from module.system_actions import (
    get_after_completion_config,
    set_after_completion_config,
)
from tasks.base.script_task_scheme import my_script_task
from utils.utils import check_hard_mirror_time


class AfterCompletionActionEditor(FlyoutViewBase):
    def __init__(
        self,
        actions: list[str],
        power_action: str,
        on_apply: Callable[[list[str], str, bool], None],
        parent=None,
    ):
        super().__init__(parent)
        self._on_apply = on_apply
        self._action_text = {
            ACTION_EXIT_GAME: QT_TRANSLATE_NOOP("AfterCompletionActionEditor", "退出游戏"),
            ACTION_EXIT_EMULATOR: QT_TRANSLATE_NOOP("AfterCompletionActionEditor", "退出模拟器"),
            ACTION_EXIT_AALC: QT_TRANSLATE_NOOP("AfterCompletionActionEditor", "退出AALC"),
        }
        self._power_items = [
            (QT_TRANSLATE_NOOP("AfterCompletionActionEditor", "无"), POWER_ACTION_NONE),
            (QT_TRANSLATE_NOOP("AfterCompletionActionEditor", "睡眠"), POWER_ACTION_SLEEP),
            (QT_TRANSLATE_NOOP("AfterCompletionActionEditor", "休眠"), POWER_ACTION_HIBERNATE),
            (QT_TRANSLATE_NOOP("AfterCompletionActionEditor", "锁屏"), POWER_ACTION_LOCK),
            (QT_TRANSLATE_NOOP("AfterCompletionActionEditor", "关机"), POWER_ACTION_SHUTDOWN),
        ]
        self._title_actions = QT_TRANSLATE_NOOP("AfterCompletionActionEditor", "前置动作（可多选）")
        self._title_power = QT_TRANSLATE_NOOP("AfterCompletionActionEditor", "最终动作（单选）")
        self._button_apply_once = QT_TRANSLATE_NOOP("AfterCompletionActionEditor", "仅本次生效")
        self._button_save_default = QT_TRANSLATE_NOOP("AfterCompletionActionEditor", "保存为默认")

        self.vbox = QVBoxLayout(self)
        self.vbox.setSpacing(10)
        self.vbox.setContentsMargins(18, 14, 18, 14)

        self.label_actions = BodyLabel(self._title_actions)
        self.vbox.addWidget(self.label_actions)

        self.box_exit_game = CheckBox(self._action_text[ACTION_EXIT_GAME], self)
        self.box_exit_emulator = CheckBox(self._action_text[ACTION_EXIT_EMULATOR], self)
        self.box_exit_aalc = CheckBox(self._action_text[ACTION_EXIT_AALC], self)
        self.vbox.addWidget(self.box_exit_game)
        self.vbox.addWidget(self.box_exit_emulator)
        self.vbox.addWidget(self.box_exit_aalc)

        self.label_power = BodyLabel(self._title_power)
        self.vbox.addWidget(self.label_power)

        self.power_combo = ComboBox(self)
        self.power_combo.addItems([self.tr(text) for text, _ in self._power_items])
        self.vbox.addWidget(self.power_combo)

        self.button_row = QHBoxLayout()
        self.button_apply = PushButton(self._button_apply_once, self)
        self.button_save = PrimaryPushButton(self._button_save_default, self)
        self.button_row.addWidget(self.button_apply)
        self.button_row.addWidget(self.button_save)
        self.vbox.addLayout(self.button_row)

        self.set_state(actions, power_action)

        self.button_apply.clicked.connect(lambda: self._apply(False))
        self.button_save.clicked.connect(lambda: self._apply(True))
        self.retranslateUi()

    def set_state(self, actions: list[str], power_action: str) -> None:
        self.box_exit_game.setChecked(ACTION_EXIT_GAME in actions)
        self.box_exit_emulator.setChecked(ACTION_EXIT_EMULATOR in actions)
        self.box_exit_aalc.setChecked(ACTION_EXIT_AALC in actions)
        self._set_power_combo(power_action)

    def _set_power_combo(self, power_action: str) -> None:
        for index, (_, value) in enumerate(self._power_items):
            if value == power_action:
                self.power_combo.setCurrentIndex(index)
                return
        self.power_combo.setCurrentIndex(0)

    def _collect_actions(self) -> list[str]:
        actions: list[str] = []
        if self.box_exit_game.isChecked():
            actions.append(ACTION_EXIT_GAME)
        if self.box_exit_emulator.isChecked():
            actions.append(ACTION_EXIT_EMULATOR)
        if self.box_exit_aalc.isChecked():
            actions.append(ACTION_EXIT_AALC)
        return actions

    def _collect_power_action(self) -> str:
        idx = max(0, self.power_combo.currentIndex())
        return self._power_items[idx][1]

    def _apply(self, permanent: bool) -> None:
        self._on_apply(self._collect_actions(), self._collect_power_action(), permanent)

    def retranslateUi(self):
        self.label_actions.setText(self.tr(self._title_actions))
        self.label_power.setText(self.tr(self._title_power))
        self.box_exit_game.setText(self.tr(self._action_text[ACTION_EXIT_GAME]))
        self.box_exit_emulator.setText(self.tr(self._action_text[ACTION_EXIT_EMULATOR]))
        self.box_exit_aalc.setText(self.tr(self._action_text[ACTION_EXIT_AALC]))
        for index, (text, _) in enumerate(self._power_items):
            self.power_combo.setItemText(index, self.tr(text))
        self.button_apply.setText(self.tr(self._button_apply_once))
        self.button_save.setText(self.tr(self._button_save_default))


class AfterCompletionSelector(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self._none_text = QT_TRANSLATE_NOOP("AfterCompletionSelector", "无")
        self._action_text = {
            ACTION_EXIT_GAME: QT_TRANSLATE_NOOP("AfterCompletionSelector", "退出游戏"),
            ACTION_EXIT_EMULATOR: QT_TRANSLATE_NOOP("AfterCompletionSelector", "退出模拟器"),
            ACTION_EXIT_AALC: QT_TRANSLATE_NOOP("AfterCompletionSelector", "退出AALC"),
        }
        self._power_text = {
            POWER_ACTION_NONE: QT_TRANSLATE_NOOP("AfterCompletionSelector", "无"),
            POWER_ACTION_SLEEP: QT_TRANSLATE_NOOP("AfterCompletionSelector", "睡眠"),
            POWER_ACTION_HIBERNATE: QT_TRANSLATE_NOOP("AfterCompletionSelector", "休眠"),
            POWER_ACTION_LOCK: QT_TRANSLATE_NOOP("AfterCompletionSelector", "锁屏"),
            POWER_ACTION_SHUTDOWN: QT_TRANSLATE_NOOP("AfterCompletionSelector", "关机"),
        }
        self._edit_button_text = QT_TRANSLATE_NOOP("AfterCompletionSelector", "编辑")
        self._saved_text = QT_TRANSLATE_NOOP("AfterCompletionSelector", "默认")
        self._once_text = QT_TRANSLATE_NOOP("AfterCompletionSelector", "本次")
        self._exit_prefix_text = QT_TRANSLATE_NOOP("AfterCompletionSelector", "退出")
        self._joiner_text = QT_TRANSLATE_NOOP("AfterCompletionSelector", "与")
        self._after_power_text = QT_TRANSLATE_NOOP("AfterCompletionSelector", "后，再{0}")
        self._power_only_text = QT_TRANSLATE_NOOP("AfterCompletionSelector", "执行{0}")
        self._do_nothing_text = QT_TRANSLATE_NOOP("AfterCompletionSelector", "什么也不干")
        self._tool_tip_text = QT_TRANSLATE_NOOP(
            "AfterCompletionSelector", "支持组合动作：退出目标后再执行电源动作，可选择仅本次或保存默认"
        )
        self._queued_text = QT_TRANSLATE_NOOP("AfterCompletionSelector", "存在另一定时任务")
        self._queued_tooltip_text = QT_TRANSLATE_NOOP(
            "AfterCompletionSelector",
            "还有排队中的自动任务，本次任务结束后不会执行收尾动作，待全部任务完成后由最后一个任务执行",
        )

        self.hbox = QHBoxLayout(self)
        self.hbox.setContentsMargins(10, 5, 10, 5)
        self.hbox.setSpacing(8)

        self.summary = BodyLabel("", self)
        self.summary.setWordWrap(True)
        self.edit_button = PushButton(self._edit_button_text, self)
        self.edit_button.setFixedWidth(72)

        self.hbox.addWidget(self.summary, stretch=1)
        self.hbox.addWidget(self.edit_button)
        self.setMinimumWidth(280)
        self._editor_dialog = None

        if cfg.get_value("keep_after_completion", False) is False:
            self._set_after_completion_config([], POWER_ACTION_NONE, persist=False)

        self.edit_button.installEventFilter(ToolTipFilter(self))
        self.summary.installEventFilter(ToolTipFilter(self.summary, position=ToolTipPosition.BOTTOM))

        self.edit_button.clicked.connect(self._show_editor)
        self.apply_style()
        # 抑制状态决定摘要口径，必须在首次 refresh_from_config 之前就绪。
        # 此刻队列逻辑尚未运行，抑制开关必为关。
        self._completion_suppressed = False
        mediator.completion_suppressed_changed.connect(self._on_completion_suppressed_changed)
        self.retranslateUi()

        qconfig.themeChangedFinished.connect(self.apply_style)

    def apply_style(self):
        set_border_style(self)

    def _summary_text(self, actions: list[str], power_action: str) -> tuple[str, str]:
        exit_names = [self.tr(self._action_text[action]) for action in actions if action in self._action_text]
        exit_targets = [
            name[len(self.tr(self._exit_prefix_text)) :] if name.startswith(self.tr(self._exit_prefix_text)) else name
            for name in exit_names
        ]
        power_text = self.tr(self._power_text.get(power_action, self._none_text))

        if exit_targets:
            exit_text = self.tr(self._joiner_text).join(exit_targets)
            exit_clause = f"{self.tr(self._exit_prefix_text)}{exit_text}"
            if power_action != POWER_ACTION_NONE:
                display_text = f"{exit_clause}{self.tr(self._after_power_text).format(power_text)}"
            else:
                display_text = exit_clause
        else:
            if power_action != POWER_ACTION_NONE:
                display_text = self.tr(self._power_only_text).format(power_text)
            else:
                display_text = self.tr(self._do_nothing_text)

        mode = self.tr(self._saved_text if cfg.get_value("keep_after_completion", False) else self._once_text)
        full_text = f"{display_text}（{mode}）"

        # 动作较多时用换行压缩宽度，完整内容通过悬浮提示查看
        if len(exit_targets) >= 3 and power_action != POWER_ACTION_NONE:
            exit_text = self.tr(self._joiner_text).join(exit_targets)
            display_text = (
                f"{self.tr(self._exit_prefix_text)}{exit_text}\n{self.tr(self._after_power_text).format(power_text)}"
            )

        return display_text, full_text

    def _show_editor(self):
        if self._editor_dialog is not None and self._editor_dialog.isVisible():
            self._editor_dialog.raise_()
            self._editor_dialog.activateWindow()
            return

        # 先刷新摘要，确保界面展示与配置一致
        self.refresh_from_config()
        actions, power_action = get_after_completion_config()
        dialog = QDialog(self.window())
        dialog.setWindowTitle(self.tr("结束后操作"))
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        dialog.setAttribute(Qt.WA_DeleteOnClose, True)
        dialog_layout = QVBoxLayout(dialog)
        dialog_layout.setContentsMargins(0, 0, 0, 0)
        editor = AfterCompletionActionEditor(
            actions,
            power_action,
            lambda selected_actions, selected_power, permanent: self._apply_from_dialog(
                selected_actions,
                selected_power,
                permanent,
                dialog,
            ),
            dialog,
        )
        dialog_layout.addWidget(editor)
        dialog.resize(360, 280)
        dialog.finished.connect(lambda _: setattr(self, "_editor_dialog", None))
        self._editor_dialog = dialog
        dialog.show()

    def _set_after_completion_config(self, actions: list[str], power_action: str, persist: bool):
        # UI 层统一先规范化一次，避免一次性设置把脏值写入配置。
        normalized_actions, normalized_power = normalize_after_completion_config(actions, power_action)
        if persist:
            set_after_completion_config(normalized_actions, normalized_power)
        else:
            cfg.unsaved_set_value("after_completion_actions", normalized_actions)
            cfg.unsaved_set_value("after_completion_power_action", normalized_power)

    def apply_selection(self, actions: list[str], power_action: str, permanent: bool):
        cfg.unsaved_set_value("keep_after_completion", permanent)
        self._set_after_completion_config(actions, power_action, persist=permanent)
        self.refresh_from_config()
        self._close_dialog()

    def set_from_external(self, actions: list[str], power_action: str):
        # 命令行/定时注入视为一次性设置，不覆盖用户默认偏好
        cfg.unsaved_set_value("keep_after_completion", False)
        self._set_after_completion_config(actions, power_action, persist=False)
        self.refresh_from_config()
        self._close_dialog()

    def _apply_from_dialog(self, actions: list[str], power_action: str, permanent: bool, dialog: QDialog):
        self.apply_selection(actions, power_action, permanent)
        try:
            dialog.close()
        except Exception:
            pass

    def _close_dialog(self):
        if self._editor_dialog is not None:
            try:
                self._editor_dialog.close()
            except Exception:
                pass
            self._editor_dialog = None

    def _hide_editor(self):
        # 兼容外部调用
        self._close_dialog()

    def _on_completion_suppressed_changed(self, suppressed: bool) -> None:
        """收尾动作被排队任务抑制时，摘要如实提示，而不是把配置清空成无。"""
        self._completion_suppressed = suppressed
        self.refresh_from_config()

    def refresh_from_config(self):
        if self._completion_suppressed:
            # 有排队任务：本次收尾不会执行，如实提示用户，配置本身保持不变。
            self.summary.setText(self.tr(self._queued_text))
            self.summary.setToolTip(self.tr(self._queued_tooltip_text))
            return
        actions, power_action = get_after_completion_config()
        summary_text, full_text = self._summary_text(actions, power_action)
        self.summary.setText(summary_text)
        self.summary.setToolTip(full_text)

    def retranslateUi(self):
        self.edit_button.setText(self.tr(self._edit_button_text))
        self.refresh_from_config()
        if self._tool_tip_text:
            self.setToolTip(self.tr(self._tool_tip_text))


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
