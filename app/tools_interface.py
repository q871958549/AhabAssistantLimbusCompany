from time import sleep

from PySide6.QtCore import QT_TRANSLATE_NOOP, Qt, QThread, Signal
from PySide6.QtWidgets import QApplication, QWidget
from qfluentwidgets import (
    ExpandLayout,
    InfoBarPosition,
    ScrollArea,
)
from qfluentwidgets import FluentIcon as FIF

from app.base_combination import BasePushSettingCard, BaseSettingCardGroup
from app.card.messagebox_custom import BaseInfoBar
from app.language_manager import LanguageManager
from module.config import cfg
from module.logger import log
from module.update.llc_localize import (
    check_llc_update,
    find_limbus_game_dir,
    has_llc_font,
    install_llc_update,
    read_local_llc_version,
)
from tasks import tools


class LLCLocalizeWorker(QThread):
    """在后台线程检查或更新零协会汉化包，避免阻塞 Qt 主线程。"""

    progress_changed = Signal(str)
    check_finished = Signal(object, str)
    install_finished = Signal(object, str)

    def __init__(self, mode: str = "update", force: bool = False, parent=None):
        super().__init__(parent)
        self.mode = mode
        self.force = force

    def run(self):
        if self.mode == "check":
            try:
                result = check_llc_update(configured_game_path=cfg.game_path)
            except Exception as exc:
                self.check_finished.emit(None, str(exc))
                return
            self.check_finished.emit(result, "")
            return

        def _on_progress(stage: str, pct: int | None) -> None:
            if stage == "checking":
                self.progress_changed.emit("检查中...")
            elif stage == "downloading":
                label = f"下载中 {pct}%" if pct is not None else "下载中..."
                self.progress_changed.emit(label)
            elif stage == "downloading_font":
                label = f"下载字体 {pct}%" if pct is not None else "下载字体中..."
                self.progress_changed.emit(label)
            elif stage == "extracting":
                self.progress_changed.emit("解压中...")
            elif stage == "installing":
                self.progress_changed.emit("安装中...")

        try:
            result = install_llc_update(
                configured_game_path=cfg.game_path,
                force=self.force,
                progress_cb=_on_progress,
            )
        except Exception as exc:
            self.install_finished.emit(None, str(exc))
            return
        self.install_finished.emit(result, "")


class ToolsInterface(ScrollArea):
    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.setObjectName("ToolsInterface")
        self.tools = {}
        self._llc_worker: LLCLocalizeWorker | None = None
        self._llc_silent_worker: LLCLocalizeWorker | None = None
        self._last_llc_remote_version: int | None = None
        self.__init_widget()
        self.__init_card()
        self.__initLayout()
        self.set_style_sheet()  # 设置滚动区域和内容容器的透明背景，使显示主窗口背景色
        self.__connect_signal()
        self.setWidget(self.scroll_widget)
        self._refresh_llc_card_status()

        LanguageManager().register_component(self)

    def __init_widget(self):
        self.scroll_widget = QWidget()
        self.scroll_widget.setObjectName("scrollWidget")
        self.expand_layout = ExpandLayout(self.scroll_widget)
        self.setWidgetResizable(True)

    def __init_card(self):
        self.tools_group = BaseSettingCardGroup(QT_TRANSLATE_NOOP("BaseSettingCardGroup", "工具箱"), self.scroll_widget)
        self.auto_battle_card = BasePushSettingCard(
            QT_TRANSLATE_NOOP("BasePushSettingCard", "运行"),
            FIF.CAFE,
            QT_TRANSLATE_NOOP("BasePushSettingCard", "自动战斗"),
            QT_TRANSLATE_NOOP(
                "BasePushSettingCard",
                "这只是一个为你自动按下P键和Enter键的小工具，不要怀抱太多期待",
            ),
            parent=self.tools_group,
        )
        self.auto_production_card = BasePushSettingCard(
            QT_TRANSLATE_NOOP("BasePushSettingCard", "运行"),
            FIF.CAFE,
            QT_TRANSLATE_NOOP("BasePushSettingCard", "自动体力换饼"),
            QT_TRANSLATE_NOOP("BasePushSettingCard", "辅助自动换饼小工具，防止体力溢出"),
            parent=self.tools_group,
        )
        self.get_screenshot_card = BasePushSettingCard(
            QT_TRANSLATE_NOOP("BasePushSettingCard", "运行"),
            FIF.CAFE,
            QT_TRANSLATE_NOOP("BasePushSettingCard", "截图小工具"),
            QT_TRANSLATE_NOOP("BasePushSettingCard", "辅助截图小工具"),
            parent=self.tools_group,
        )
        self.llc_localize_card = BasePushSettingCard(
            QT_TRANSLATE_NOOP("BasePushSettingCard", "检查更新"),
            FIF.LANGUAGE,
            QT_TRANSLATE_NOOP("BasePushSettingCard", "零协会汉化包更新"),
            QT_TRANSLATE_NOOP("BasePushSettingCard", "一键检查并更新《边狱巴士》零协会中文语言包"),
            parent=self.tools_group,
        )

    def __initLayout(self):
        self.tools_group.addSettingCard(self.auto_battle_card)
        self.tools_group.addSettingCard(self.auto_production_card)
        self.tools_group.addSettingCard(self.get_screenshot_card)
        self.tools_group.addSettingCard(self.llc_localize_card)

        self.expand_layout.addWidget(self.tools_group)

    def set_style_sheet(self):
        self.setStyleSheet("""
                SettingInterface, #scrollWidget {
                    background-color: transparent;
                }
                QScrollArea {
                    background-color: transparent;
                    border: none;
                }
            """)

    def __connect_signal(self):
        self.auto_battle_card.clicked.connect(
            lambda: self._tool_start(
                "battle",
                self.auto_battle_card,
            )
        )
        self.auto_production_card.clicked.connect(lambda: self._tool_start("production", self.auto_production_card))
        self.get_screenshot_card.clicked.connect(lambda: self._tool_start("screenshot", self.get_screenshot_card))
        self.llc_localize_card.clicked.connect(lambda: self.start_llc_update(force=False))

    def _tool_start(self, tool_name: str, card: BasePushSettingCard):
        if tool_name in self.tools:
            tool = self.tools[tool_name]
            if isinstance(tool.w, QWidget):
                tool.w.activateWindow()
                tool.w.raise_()
            return
        tool = tools.start(tool_name)
        self.tools[tool_name] = tool
        while tool.initialized is False:
            QApplication.processEvents()
            sleep(0.01)
        if tool.initialized is None:
            self.tools.pop(tool_name, None)
            return
        self._update_running_button(card)
        tool.w.destroyed.connect(lambda _: self.tools.pop(tool_name, None))
        tool.w.destroyed.connect(lambda _: self._restore_button_style(card))
        if tool_name == "screenshot":
            tool.w.on_saved_timestr.connect(self._onScreenshotToolButtonPressed)
        if isinstance(tool.w, QThread):
            tool.w.start()

    def _update_running_button(self, card: BasePushSettingCard):
        card.button.setText(QT_TRANSLATE_NOOP("BasePushSettingCard", "运行中"))
        card.update_button(is_running=True)

    def _restore_button_style(self, card: BasePushSettingCard):
        card.button.setText(QT_TRANSLATE_NOOP("BasePushSettingCard", "运行"))
        card.update_button(is_running=False)

    def _onScreenshotToolButtonPressed(self, time_str: str):
        title = QT_TRANSLATE_NOOP("BaseInfoBar", "截图完成")
        msg = QT_TRANSLATE_NOOP("BaseInfoBar", "图片保存为 AALC > screenshot_{time_str}.png")
        BaseInfoBar.success(
            title=title,
            content=msg,
            content_kwargs={"time_str": time_str},
            orient=Qt.Horizontal,
            isClosable=True,
            position=InfoBarPosition.BOTTOM_RIGHT,
            duration=-1,
            parent=self,
        )

    def _refresh_llc_card_status(self, remote_version: int | None = None) -> None:
        """读取本地已安装汉化版本并更新卡片说明文案（仅本地 I/O，不发起网络请求）。"""
        if remote_version is not None:
            self._last_llc_remote_version = remote_version
        effective_remote = remote_version if remote_version is not None else self._last_llc_remote_version

        game_dir = find_limbus_game_dir(configured_game_path=cfg.game_path)
        if game_dir is None:
            self.llc_localize_card.contentLabel.setText(self.tr("未自动检测到游戏目录，点击尝试检查更新"))
            return
        local_version = read_local_llc_version(game_dir)
        local_label = str(local_version) if local_version is not None else self.tr("未安装")
        if effective_remote is not None and (local_version is None or effective_remote > local_version):
            self.llc_localize_card.contentLabel.setText(
                self.tr("当前本地版本：{0} → 线上最新：{1}（点击立即更新）").format(local_label, effective_remote)
            )
            return
        if local_version is not None and not has_llc_font(game_dir):
            self.llc_localize_card.contentLabel.setText(
                self.tr("当前本地版本：{0} · 缺失中文字体（点击自动补全）").format(local_label)
            )
            return
        self.llc_localize_card.contentLabel.setText(
            self.tr("当前本地版本：{0} · 一键检查并更新零协会汉化包").format(local_label)
        )

    def start_llc_update(self, force: bool = False) -> None:
        """在后台一键检查并安装最新零协会汉化包。"""
        if self._llc_worker is not None and self._llc_worker.isRunning():
            return

        self.llc_localize_card.button.setEnabled(False)
        self.llc_localize_card.button.setText(self.tr("检查中..."))
        self.llc_localize_card.update_button(is_running=True)

        worker = LLCLocalizeWorker(mode="update", force=force, parent=self)
        worker.progress_changed.connect(self._on_llc_progress)
        worker.install_finished.connect(self._on_llc_install_finished)
        worker.finished.connect(worker.deleteLater)
        self._llc_worker = worker
        worker.start()

    def _on_llc_progress(self, status_text: str) -> None:
        self.llc_localize_card.button.setText(self.tr(status_text))

    def _on_llc_install_finished(self, result, error_msg: str) -> None:
        self._llc_worker = None
        self._last_llc_remote_version = None
        self.llc_localize_card.button.setEnabled(True)
        self.llc_localize_card.button.setText(self.tr("检查更新"))
        self.llc_localize_card.update_button(is_running=False)
        self._refresh_llc_card_status()

        if error_msg or result is None:
            log.warning(f"零协会汉化包更新失败: {error_msg}")
            BaseInfoBar.error(
                title=QT_TRANSLATE_NOOP("BaseInfoBar", "汉化更新失败"),
                content=error_msg or self.tr("请检查网络连接或游戏目录设置"),
                orient=Qt.Horizontal,
                isClosable=True,
                position=InfoBarPosition.BOTTOM_RIGHT,
                duration=6000,
                parent=self,
            )
            return

        log.info(result.message)
        BaseInfoBar.success(
            title=QT_TRANSLATE_NOOP("BaseInfoBar", "汉化更新完成" if result.updated else "汉化已是最新"),
            content=result.message,
            orient=Qt.Horizontal,
            isClosable=True,
            position=InfoBarPosition.BOTTOM_RIGHT,
            duration=6000 if result.game_running else 4000,
            parent=self,
        )

    def start_llc_silent_check(self, on_update_available) -> None:
        """静默检查汉化是否有新版本；仅当本地已安装汉化且线上有新版时触发回调。"""
        if self._llc_silent_worker is not None and self._llc_silent_worker.isRunning():
            return
        game_dir = find_limbus_game_dir(configured_game_path=cfg.game_path)
        if game_dir is None or read_local_llc_version(game_dir) is None:
            return

        worker = LLCLocalizeWorker(mode="check", parent=self)

        def _handle_result(result, error_msg: str) -> None:
            self._llc_silent_worker = None
            if error_msg or result is None:
                if error_msg:
                    log.debug(f"启动静默检查零协会汉化更新跳过: {error_msg}")
                return
            if result.has_update:
                self._refresh_llc_card_status(remote_version=result.remote_version)
                on_update_available(result)

        worker.check_finished.connect(_handle_result)
        worker.finished.connect(worker.deleteLater)
        self._llc_silent_worker = worker
        worker.start()

    def wait_llc_workers(self, timeout_ms: int = 1500) -> None:
        """退出窗口前短暂等待汉化后台检查/更新线程安全收尾。"""
        for worker in (self._llc_silent_worker, self._llc_worker):
            if worker is not None and worker.isRunning():
                worker.wait(timeout_ms)

    def retranslateUi(self):
        self.tools_group.retranslateUi()
        self.auto_battle_card.retranslateUi()
        self.auto_production_card.retranslateUi()
        self.get_screenshot_card.retranslateUi()
        self.llc_localize_card.retranslateUi()
        self._refresh_llc_card_status()
