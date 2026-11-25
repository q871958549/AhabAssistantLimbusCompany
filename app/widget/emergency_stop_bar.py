import time

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QWidget


def to_qt_key_sequence(hotkey: str | None) -> str:
    """将配置中的 pynput 风格热键（如 `<ctrl>+q`）转换为 Qt 快捷键字符串。"""
    if not hotkey or not isinstance(hotkey, str):
        return ""
    token_map = {
        "ctrl": "Ctrl",
        "control": "Ctrl",
        "ctrl_l": "Ctrl",
        "ctrl_r": "Ctrl",
        "alt": "Alt",
        "alt_l": "Alt",
        "alt_r": "Alt",
        "shift": "Shift",
        "shift_l": "Shift",
        "shift_r": "Shift",
        "cmd": "Meta",
        "super": "Meta",
        "win": "Meta",
    }
    parts = []
    for raw in hotkey.split("+"):
        cleaned = raw.strip().strip("<>").lower()
        if not cleaned:
            continue
        if cleaned in token_map:
            parts.append(token_map[cleaned])
        elif len(cleaned) == 1:
            parts.append(cleaned.upper())
        else:
            parts.append(cleaned.capitalize())
    return "+".join(parts)


def format_elapsed_duration(total_seconds: float) -> str:
    """将运行时长格式化为紧凑计时文本（MM:SS 或 H:MM:SS）。"""
    seconds = max(0, int(total_seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _repolish(widget: QWidget) -> None:
    style = widget.style()
    if style is not None:
        style.unpolish(widget)
        style.polish(widget)
    widget.update()


class EmergencyStopOverlay(QWidget):
    """任务运行期间始终置顶且不抢焦点的悬浮急停条。"""

    stop_requested = Signal()
    pause_toggled = Signal()

    def __init__(self, parent=None, shortcut_hint: str = ""):
        super().__init__(parent)
        self.setObjectName("emergency_stop_overlay")
        self.setWindowFlags(
            Qt.Tool
            | Qt.FramelessWindowHint
            | Qt.WindowStaysOnTopHint
            | Qt.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setFocusPolicy(Qt.NoFocus)

        self._user_moved = False
        self._drag_offset = None
        self._paused = False
        self._stopping = False
        self._shortcut_hint = shortcut_hint or ""

        self._elapsed_base_seconds = 0.0
        self._run_started_monotonic: float | None = None
        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(1000)
        self._elapsed_timer.timeout.connect(self._refresh_elapsed_label)

        self._init_ui()
        self.sync_state(paused=False, stopping=False)

    def _init_ui(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        self.container = QFrame(self)
        self.container.setObjectName("emergency_stop_container")
        self.container.setStyleSheet(
            """
            QFrame#emergency_stop_container {
                background-color: rgba(20, 21, 26, 238);
                border: 1px solid rgba(255, 255, 255, 42);
                border-radius: 21px;
            }
            QFrame#emergency_stop_container[state="paused"] {
                border: 1px solid rgba(245, 158, 11, 155);
            }
            QFrame#emergency_stop_container[state="stopping"] {
                border: 1px solid rgba(248, 113, 113, 175);
            }
            QLabel#emergency_drag_handle {
                color: rgba(212, 212, 216, 155);
                font-size: 13px;
                font-weight: 700;
                padding: 0 2px 0 0;
            }
            QLabel#emergency_status_dot {
                border-radius: 4px;
                background-color: #22C55E;
            }
            QLabel#emergency_status_dot[state="paused"] {
                background-color: #F59E0B;
            }
            QLabel#emergency_status_dot[state="stopping"] {
                background-color: #FB7185;
            }
            QLabel#emergency_status_label {
                color: #F4F4F5;
                font-size: 13px;
                font-weight: 600;
                padding: 0 2px 0 0;
            }
            QLabel#emergency_status_label[state="paused"] {
                color: #FDE68A;
            }
            QLabel#emergency_status_label[state="stopping"] {
                color: #FDA4AF;
            }
            QLabel#emergency_elapsed_label {
                color: rgba(228, 228, 231, 170);
                font-family: "JetBrains Mono", "Consolas", "DejaVu Sans Mono", monospace;
                font-size: 12px;
                font-weight: 500;
                padding: 0 2px;
            }
            QFrame#emergency_divider {
                background-color: rgba(255, 255, 255, 34);
                border: none;
            }
            QPushButton#emergency_pause_button {
                background-color: rgba(255, 255, 255, 22);
                color: #F4F4F5;
                border: 1px solid rgba(255, 255, 255, 34);
                border-radius: 13px;
                padding: 5px 12px;
                min-height: 18px;
                font-size: 12px;
                font-weight: 600;
            }
            QPushButton#emergency_pause_button:hover {
                background-color: rgba(255, 255, 255, 38);
            }
            QPushButton#emergency_pause_button:pressed {
                background-color: rgba(255, 255, 255, 18);
            }
            QPushButton#emergency_pause_button[paused="true"] {
                background-color: rgba(245, 158, 11, 52);
                color: #FDE68A;
                border: 1px solid rgba(245, 158, 11, 185);
            }
            QPushButton#emergency_pause_button[paused="true"]:hover {
                background-color: rgba(245, 158, 11, 78);
            }
            QPushButton#emergency_pause_button:disabled {
                background-color: rgba(255, 255, 255, 12);
                color: rgba(244, 244, 245, 95);
                border: 1px solid rgba(255, 255, 255, 18);
            }
            QPushButton#emergency_stop_button {
                background-color: #DC2626;
                color: #FFFFFF;
                border: 1px solid rgba(248, 113, 113, 185);
                border-radius: 13px;
                padding: 5px 15px;
                min-height: 18px;
                font-size: 13px;
                font-weight: 700;
            }
            QPushButton#emergency_stop_button:hover {
                background-color: #EF4444;
                border: 1px solid #FCA5A5;
            }
            QPushButton#emergency_stop_button:pressed {
                background-color: #B91C1C;
            }
            QPushButton#emergency_stop_button:disabled {
                background-color: rgba(153, 27, 27, 195);
                color: rgba(255, 255, 255, 195);
                border: 1px solid rgba(248, 113, 113, 95);
            }
            QLabel#emergency_shortcut_badge {
                background-color: rgba(255, 255, 255, 14);
                color: rgba(212, 212, 216, 185);
                border: 1px solid rgba(255, 255, 255, 28);
                border-radius: 5px;
                padding: 2px 6px;
                font-family: "JetBrains Mono", "Consolas", "DejaVu Sans Mono", monospace;
                font-size: 10px;
                font-weight: 600;
            }
            """
        )

        layout = QHBoxLayout(self.container)
        layout.setContentsMargins(12, 6, 10, 6)
        layout.setSpacing(8)

        self.drag_handle = QLabel("⋮⋮", self.container)
        self.drag_handle.setObjectName("emergency_drag_handle")
        self.drag_handle.setCursor(Qt.SizeAllCursor)
        self.drag_handle.setToolTip(self.tr("按住拖动急停条位置"))

        self.status_dot = QLabel(self.container)
        self.status_dot.setObjectName("emergency_status_dot")
        self.status_dot.setFixedSize(8, 8)
        self.status_dot.setCursor(Qt.SizeAllCursor)

        self.status_label = QLabel(self.container)
        self.status_label.setObjectName("emergency_status_label")
        self.status_label.setCursor(Qt.SizeAllCursor)

        self.elapsed_label = QLabel("00:00", self.container)
        self.elapsed_label.setObjectName("emergency_elapsed_label")
        self.elapsed_label.setCursor(Qt.SizeAllCursor)
        self.elapsed_label.setToolTip(self.tr("当前任务已运行时间"))

        self.divider = QFrame(self.container)
        self.divider.setObjectName("emergency_divider")
        self.divider.setFixedSize(1, 16)

        self.pause_button = QPushButton(self.container)
        self.pause_button.setObjectName("emergency_pause_button")
        self.pause_button.setFocusPolicy(Qt.NoFocus)
        self.pause_button.setCursor(Qt.PointingHandCursor)
        self.pause_button.clicked.connect(self._on_pause_clicked)

        self.stop_button = QPushButton(self.container)
        self.stop_button.setObjectName("emergency_stop_button")
        self.stop_button.setFocusPolicy(Qt.NoFocus)
        self.stop_button.setCursor(Qt.PointingHandCursor)
        self.stop_button.clicked.connect(self._on_stop_clicked)

        self.shortcut_label = QLabel(self.container)
        self.shortcut_label.setObjectName("emergency_shortcut_badge")
        self.shortcut_label.setCursor(Qt.SizeAllCursor)
        self.shortcut_label.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self._update_stop_button_text()

        layout.addWidget(self.drag_handle, 0, Qt.AlignVCenter)
        layout.addWidget(self.status_dot, 0, Qt.AlignVCenter)
        layout.addWidget(self.status_label, 0, Qt.AlignVCenter)
        layout.addWidget(self.elapsed_label, 0, Qt.AlignVCenter)
        layout.addWidget(self.divider, 0, Qt.AlignVCenter)
        layout.addWidget(self.pause_button, 0, Qt.AlignVCenter)
        layout.addWidget(self.stop_button, 0, Qt.AlignVCenter)
        layout.addWidget(self.shortcut_label, 0, Qt.AlignVCenter)
        root.addWidget(self.container)

    def _on_pause_clicked(self) -> None:
        if not self._stopping:
            self.pause_toggled.emit()

    def _on_stop_clicked(self) -> None:
        if not self._stopping:
            self.stop_requested.emit()

    def _current_elapsed_seconds(self) -> float:
        if self._run_started_monotonic is None:
            return self._elapsed_base_seconds
        return self._elapsed_base_seconds + max(0.0, time.monotonic() - self._run_started_monotonic)

    def _freeze_elapsed(self) -> None:
        if self._run_started_monotonic is not None:
            self._elapsed_base_seconds = self._current_elapsed_seconds()
            self._run_started_monotonic = None
        if self._elapsed_timer.isActive():
            self._elapsed_timer.stop()

    def _resume_elapsed(self) -> None:
        if self._run_started_monotonic is None:
            self._run_started_monotonic = time.monotonic()
        if not self._elapsed_timer.isActive():
            self._elapsed_timer.start()

    def _reset_elapsed(self) -> None:
        self._elapsed_base_seconds = 0.0
        self._run_started_monotonic = None
        if self._elapsed_timer.isActive():
            self._elapsed_timer.stop()
        self.elapsed_label.setText("00:00")

    def _refresh_elapsed_label(self) -> None:
        self.elapsed_label.setText(format_elapsed_duration(self._current_elapsed_seconds()))

    def _update_stop_button_text(self):
        hint = f" ({self._shortcut_hint})" if self._shortcut_hint else ""
        if self._stopping:
            self.stop_button.setText(self.tr("停止中..."))
            self.stop_button.setToolTip(self.tr("正在安全停止脚本并释放输入，请稍候..."))
        else:
            self.stop_button.setText(self.tr("急停"))
            self.stop_button.setToolTip(self.tr("立即停止当前运行的脚本") + hint)

        has_hint = bool(self._shortcut_hint)
        self.shortcut_label.setText(self._shortcut_hint)
        self.shortcut_label.setVisible(has_hint)
        if has_hint:
            self.shortcut_label.setToolTip(self.tr("急停快捷键") + f": {self._shortcut_hint}")

    def set_shortcut_hint(self, shortcut_hint: str):
        self._shortcut_hint = shortcut_hint or ""
        self._update_stop_button_text()
        self.adjustSize()

    def sync_state(self, paused: bool = False, stopping: bool = False):
        self._stopping = bool(stopping)
        self._paused = bool(paused) and not self._stopping

        if self._stopping:
            state = "stopping"
            self._freeze_elapsed()
            self.status_label.setText(self.tr("正在急停..."))
            self.pause_button.setText(self.tr("暂停"))
            self.pause_button.setEnabled(False)
            self.stop_button.setEnabled(False)
        elif self._paused:
            state = "paused"
            self._freeze_elapsed()
            self.status_label.setText(self.tr("已暂停"))
            self.pause_button.setText(self.tr("继续"))
            self.pause_button.setToolTip(self.tr("恢复脚本继续运行"))
            self.pause_button.setEnabled(True)
            self.stop_button.setEnabled(True)
        else:
            state = "running"
            if self.isVisible():
                self._resume_elapsed()
            self.status_label.setText(self.tr("运行中"))
            self.pause_button.setText(self.tr("暂停"))
            self.pause_button.setToolTip(self.tr("暂停当前脚本操作"))
            self.pause_button.setEnabled(True)
            self.stop_button.setEnabled(True)

        self._update_stop_button_text()
        self._refresh_elapsed_label()

        self.container.setProperty("state", state)
        self.status_dot.setProperty("state", state)
        self.status_label.setProperty("state", state)
        self.pause_button.setProperty("paused", "true" if self._paused else "false")
        for widget in (self.container, self.status_dot, self.status_label, self.pause_button, self.stop_button):
            _repolish(widget)
        self.adjustSize()

    def _position_overlay(self):
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return
        geom = screen.availableGeometry()
        if not self._user_moved:
            x = geom.left() + max(0, (geom.width() - self.width()) // 2)
            y = geom.top() + 14
            self.move(x, y)
            return
        cur = self.pos()
        max_x = max(geom.left(), geom.right() - self.width() + 1)
        max_y = max(geom.top(), geom.bottom() - self.height() + 1)
        clamped_x = max(geom.left(), min(cur.x(), max_x))
        clamped_y = max(geom.top(), min(cur.y(), max_y))
        self.move(clamped_x, clamped_y)

    def show_overlay(self, paused: bool = False):
        self._reset_elapsed()
        self.sync_state(paused=paused, stopping=False)
        if not paused:
            self._resume_elapsed()
        self._position_overlay()
        self.show()
        self.raise_()

    def hide_overlay(self, close: bool = False):
        self._reset_elapsed()
        self._stopping = False
        self._paused = False
        self.hide()
        if close:
            self.close()

    def retranslateUi(self):
        self.drag_handle.setToolTip(self.tr("按住拖动急停条位置"))
        self.elapsed_label.setToolTip(self.tr("当前任务已运行时间"))
        self.sync_state(paused=self._paused, stopping=self._stopping)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            win = self.windowHandle()
            if win is not None and win.startSystemMove():
                self._user_moved = True
                event.accept()
                return
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_offset is not None and event.buttons() & Qt.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            self._user_moved = True
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._drag_offset = None
        super().mouseReleaseEvent(event)
