from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
)
from qfluentwidgets import BodyLabel, PrimaryPushButton, PushButton, SubtitleLabel

from app import all_sinners_name
from tasks.teams.team_formation import find_matching_mirror_sinner_order, normalize_sinner_order

SINNER_DISPLAY_NAMES: tuple[str, ...] = (
    "李箱",
    "浮士德",
    "堂吉诃德",
    "良秀",
    "默尔索",
    "鸿璐",
    "希斯克利夫",
    "以实玛利",
    "罗佳",
    "辛克莱",
    "奥提斯",
    "格里高尔",
)


def format_daily_formation_summary(sinner_order, team_number: int) -> str:
    """生成日常编队按钮文案，反映当前是否已自定义或将自动沿用镜牢配置。"""
    normalized = normalize_sinner_order(sinner_order)
    selected_count = sum(1 for val in normalized if val > 0)
    if selected_count > 0:
        return f"已选 {selected_count} 人"
    mirror_order, _ = find_matching_mirror_sinner_order(team_number)
    if mirror_order is not None:
        return "自动(沿用镜牢队伍)"
    return "自动(默认顺选)"


class _DailySinnerCard(QFrame):
    """隔离的 12 罪人点击卡片，不发出全局 Mirror mediator 信号。"""

    def __init__(self, index: int, sinner_key: str, display_name: str, on_clicked, parent=None) -> None:
        super().__init__(parent)
        self.index = index
        self._on_clicked = on_clicked
        self.setFixedSize(104, 156)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        self.pic_frame = QFrame(self)
        self.pic_frame.setGeometry(0, 0, 104, 156)
        self.pic_frame.setStyleSheet(
            f"""
            QFrame {{
                background-color: #1f1f24;
                border-image: url(./assets/app/sinner/{sinner_key}/Sinner.png) 0 0 0 0 stretch stretch;
                border-radius: 10px;
                border: 2px solid rgba(255, 255, 255, 36);
            }}
            """
        )

        self.order_label = QLabel(self)
        self.order_label.setGeometry(0, 26, 104, 48)
        self.order_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.order_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        order_font = QFont(self.order_label.font())
        order_font.setPointSize(24)
        order_font.setBold(True)
        self.order_label.setFont(order_font)

        self.name_label = QLabel(display_name, self)
        self.name_label.setGeometry(4, 124, 96, 28)
        self.name_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.name_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.name_label.setStyleSheet(
            """
            QLabel {
                color: #FBC500;
                background-color: rgba(0, 0, 0, 145);
                border-radius: 6px;
                padding: 2px 6px;
                font-size: 13px;
                font-weight: 600;
            }
            """
        )
        self.set_order(0)

    def set_order(self, order: int) -> None:
        if order > 0:
            self.order_label.setText(str(order))
            color = "#22FFE3" if order >= 8 else "#FFB900"
            border = "#22FFE3" if order >= 8 else "#FFB900"
            self.order_label.setStyleSheet(
                f"color: {color}; background-color: rgba(0, 0, 0, 115); border-radius: 8px;"
            )
            self.order_label.show()
            self.setStyleSheet(
                f"QFrame {{ border: 2px solid {border}; border-radius: 10px; }}"
            )
        else:
            self.order_label.setText("")
            self.order_label.hide()
            self.setStyleSheet(
                "QFrame { border: 2px solid rgba(255, 255, 255, 30); border-radius: 10px; }"
            )

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._on_clicked(self.index)
            event.accept()
            return
        super().mousePressEvent(event)


class DailyFormationDialog(QDialog):
    """日常任务出战罪人顺序配置弹窗。"""

    def __init__(self, initial_order, team_number: int = 1, parent=None) -> None:
        super().__init__(parent)
        self.team_number = team_number
        self._order: list[int] = normalize_sinner_order(initial_order)
        self.setWindowTitle("日常出战罪人编队")
        self.setModal(True)

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(18, 16, 18, 16)
        root_layout.setSpacing(12)

        title_label = SubtitleLabel("日常出战罪人编队", self)
        desc_label = BodyLabel(
            "按点击顺序编号（1~12）；游戏内已按此编队选好时直接跳过不重设，空编队或与配置不一致时自动补全/修正。",
            self,
        )
        desc_label.setWordWrap(True)
        root_layout.addWidget(title_label)
        root_layout.addWidget(desc_label)

        grid = QGridLayout()
        grid.setSpacing(10)
        self.cards: list[_DailySinnerCard] = []
        for idx, (key, name) in enumerate(zip(all_sinners_name, SINNER_DISPLAY_NAMES)):
            card = _DailySinnerCard(idx, key, name, self.toggle_sinner, parent=self)
            self.cards.append(card)
            grid.addWidget(card, idx // 6, idx % 6)
        root_layout.addLayout(grid)

        self.status_label = BodyLabel("", self)
        root_layout.addWidget(self.status_label)

        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(10)

        self.sync_mirror_button = PushButton("同步镜牢同编号队伍", self)
        mirror_order, _ = find_matching_mirror_sinner_order(self.team_number)
        self.sync_mirror_button.setEnabled(mirror_order is not None)
        self.sync_mirror_button.clicked.connect(self.sync_from_mirror_team)

        self.clear_button = PushButton("清空（自动匹配）", self)
        self.clear_button.clicked.connect(self.clear_order)

        self.cancel_button = PushButton("取消", self)
        self.cancel_button.clicked.connect(self.reject)

        self.save_button = PrimaryPushButton("保存", self)
        self.save_button.clicked.connect(self.accept)

        btn_layout.addWidget(self.sync_mirror_button)
        btn_layout.addWidget(self.clear_button)
        btn_layout.addStretch(1)
        btn_layout.addWidget(self.cancel_button)
        btn_layout.addWidget(self.save_button)
        root_layout.addLayout(btn_layout)

        self._refresh_cards()

    def toggle_sinner(self, index: int) -> None:
        if not (0 <= index < 12):
            return
        current = self._order[index]
        if current > 0:
            self._order[index] = 0
            for i in range(12):
                if self._order[i] > current:
                    self._order[i] -= 1
        else:
            self._order[index] = max(self._order) + 1
        self._refresh_cards()

    def sync_from_mirror_team(self) -> bool:
        mirror_order, _ = find_matching_mirror_sinner_order(self.team_number)
        if mirror_order is None:
            return False
        self._order = list(mirror_order)
        self._refresh_cards()
        return True

    def clear_order(self) -> None:
        self._order = [0] * 12
        self._refresh_cards()

    def get_sinner_order(self) -> list[int]:
        return list(self._order)

    def _refresh_cards(self) -> None:
        for idx, card in enumerate(self.cards):
            card.set_order(self._order[idx])
        selected = sum(1 for val in self._order if val > 0)
        if selected > 0:
            self.status_label.setText(f"当前已指定 {selected}/12 名罪人出战顺序")
        else:
            self.status_label.setText(
                f"当前未手动指定：{format_daily_formation_summary(self._order, self.team_number)}"
            )
