from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QWidget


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
        self._shortcut_hint = shortcut_hint

        self._init_ui()
        self.sync_state(paused=False)

    def _init_ui(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        self.container = QFrame(self)
        self.container.setObjectName("emergency_stop_container")
        self.container.setStyleSheet(
            """
            QFrame#emergency_stop_container {
                background-color: rgba(24, 24, 29, 232);
                border: 1px solid rgba(255, 255, 255, 45);
                border-radius: 20px;
            }
            QLabel#emergency_status_label {
                color: #F4F4F5;
                font-size: 13px;
                font-weight: 600;
                padding: 0 6px 0 4px;
            }
            QPushButton#emergency_pause_button {
                background-color: rgba(255, 255, 255, 24);
                color: #F4F4F5;
                border: 1px solid rgba(255, 255, 255, 36);
                border-radius: 14px;
                padding: 5px 12px;
                font-size: 12px;
                font-weight: 600;
            }
            QPushButton#emergency_pause_button:hover {
                background-color: rgba(255, 255, 255, 42);
            }
            QPushButton#emergency_stop_button {
                background-color: #D92D20;
                color: #FFFFFF;
                border: none;
                border-radius: 14px;
                padding: 5px 14px;
                font-size: 13px;
                font-weight: 700;
            }
            QPushButton#emergency_stop_button:hover {
                background-color: #F04438;
            }
            QPushButton#emergency_stop_button:pressed {
                background-color: #B42318;
            }
            """
        )

        layout = QHBoxLayout(self.container)
        layout.setContentsMargins(12, 6, 8, 6)
        layout.setSpacing(8)

        self.status_label = QLabel(self.container)
        self.status_label.setObjectName("emergency_status_label")

        self.pause_button = QPushButton(self.container)
        self.pause_button.setObjectName("emergency_pause_button")
        self.pause_button.setFocusPolicy(Qt.NoFocus)
        self.pause_button.setCursor(Qt.PointingHandCursor)
        self.pause_button.clicked.connect(self.pause_toggled.emit)

        self.stop_button = QPushButton(self.container)
        self.stop_button.setObjectName("emergency_stop_button")
        self.stop_button.setFocusPolicy(Qt.NoFocus)
        self.stop_button.setCursor(Qt.PointingHandCursor)
        self.stop_button.clicked.connect(self.stop_requested.emit)
        self._update_stop_button_text()

        layout.addWidget(self.status_label)
        layout.addWidget(self.pause_button)
        layout.addWidget(self.stop_button)
        root.addWidget(self.container)

    def _update_stop_button_text(self):
        hint = f" ({self._shortcut_hint})" if self._shortcut_hint else ""
        self.stop_button.setText(self.tr("急停"))
        self.stop_button.setToolTip(self.tr("立即终止当前运行的脚本") + hint)

    def set_shortcut_hint(self, shortcut_hint: str):
        self._shortcut_hint = shortcut_hint or ""
        self._update_stop_button_text()
        self.adjustSize()

    def sync_state(self, paused: bool = False):
        self._paused = bool(paused)
        if self._paused:
            self.status_label.setText(self.tr("⋮⋮ AALC 已暂停"))
            self.pause_button.setText(self.tr("继续"))
        else:
            self.status_label.setText(self.tr("⋮⋮ AALC 运行中"))
            self.pause_button.setText(self.tr("暂停"))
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
        self.sync_state(paused=paused)
        self._position_overlay()
        self.show()
        self.raise_()

    def hide_overlay(self, close: bool = False):
        self.hide()
        if close:
            self.close()

    def retranslateUi(self):
        self._update_stop_button_text()
        self.sync_state(paused=self._paused)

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
