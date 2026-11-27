from typing import Callable

from PySide6.QtCore import QT_TRANSLATE_NOOP, Qt
from PySide6.QtWidgets import QDialog, QFrame, QHBoxLayout, QVBoxLayout
from qfluentwidgets import (
    BodyLabel,
    CheckBox,
    ComboBox,
    FlyoutViewBase,
    PrimaryPushButton,
    PushButton,
    ToolTipFilter,
    ToolTipPosition,
    qconfig,
)

from app import mediator
from app.common.ui_config import set_border_style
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
from module.config import cfg
from module.system_actions import (
    get_after_completion_config,
    set_after_completion_config,
)


class AfterCompletionActionEditor(FlyoutViewBase):
    """任务完成后前置动作与最终电源动作编辑面板。"""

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
    """主界面“之后”操作选择器，展示摘要并弹出编辑器。"""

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
