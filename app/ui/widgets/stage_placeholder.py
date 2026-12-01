"""Clean view wrapper for upcoming phase screens before full integration."""

from __future__ import annotations

from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

from app.ui.theme import COLORS
from app.ui.widgets.common import PageHeader


class StageModuleView(QWidget):
    """Structured screen summarizing an upcoming phase's module entry point."""

    def __init__(self, title: str, subtitle: str, phase_label: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)
        layout.addWidget(PageHeader(title, subtitle))

        card = QFrame()
        card.setObjectName("Card")
        c_layout = QVBoxLayout(card)
        c_layout.setContentsMargins(18, 18, 18, 18)
        lbl = QLabel(phase_label)
        lbl.setWordWrap(True)
        lbl.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 13px; background: transparent;")
        c_layout.addWidget(lbl)
        layout.addWidget(card)
        layout.addStretch(1)
