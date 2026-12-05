"""Dark Industrial UI theme and palette for Auto-Annotations V2."""

from __future__ import annotations

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

COLORS = {
    "bg_canvas": "#0B0F14",
    "bg_sidebar": "#111720",
    "bg_surface": "#161E29",
    "bg_elevated": "#1D2735",
    "bg_hover": "#243041",
    "border": "#2A3648",
    "border_strong": "#3A4B63",
    "text_primary": "#E6EDF5",
    "text_secondary": "#95A4B8",
    "text_muted": "#67768B",
    "accent": "#F59E0B",
    "accent_hover": "#FBBF24",
    "cyan": "#38BDF8",
    "emerald": "#10B981",
    "rose": "#F43F5E",
    "violet": "#A855F7",
}

V2_QSS = f"""
QWidget {{
    background-color: {COLORS["bg_canvas"]};
    color: {COLORS["text_primary"]};
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
}}
QFrame#Sidebar {{
    background-color: {COLORS["bg_sidebar"]};
    border-right: 1px solid {COLORS["border"]};
}}
QFrame#TopBar {{
    background-color: {COLORS["bg_sidebar"]};
    border-bottom: 1px solid {COLORS["border"]};
}}
QFrame#Card {{
    background-color: {COLORS["bg_surface"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 8px;
}}
QLabel#PageTitle {{
    font-size: 19px;
    font-weight: 700;
    color: {COLORS["text_primary"]};
    background: transparent;
}}
QLabel#PageSubtitle {{
    font-size: 12px;
    color: {COLORS["text_secondary"]};
    background: transparent;
}}
QLabel#SectionTitle {{
    font-size: 14px;
    font-weight: 600;
    color: {COLORS["text_primary"]};
    background: transparent;
}}
QPushButton {{
    background-color: {COLORS["bg_elevated"]};
    border: 1px solid {COLORS["border_strong"]};
    border-radius: 6px;
    padding: 7px 14px;
    color: {COLORS["text_primary"]};
}}
QPushButton:hover {{
    background-color: {COLORS["bg_hover"]};
}}
QPushButton:disabled {{
    color: {COLORS["text_muted"]};
}}
QPushButton#PrimaryButton {{
    background-color: {COLORS["accent"]};
    border: 1px solid {COLORS["accent"]};
    color: #0B0F14;
    font-weight: 700;
}}
QPushButton#PrimaryButton:hover {{
    background-color: {COLORS["accent_hover"]};
}}
QPushButton#SuccessButton {{
    background-color: {COLORS["emerald"]};
    border: 1px solid {COLORS["emerald"]};
    color: #07130E;
    font-weight: 600;
}}
QPushButton#DangerButton {{
    background-color: {COLORS["rose"]};
    border: 1px solid {COLORS["rose"]};
    color: #FFFFFF;
    font-weight: 600;
}}
QPushButton#NavButton {{
    text-align: left;
    padding: 8px 12px;
    margin: 2px 8px;
    border-radius: 6px;
    border: 1px solid transparent;
    background-color: transparent;
    color: {COLORS["text_secondary"]};
}}
QPushButton#NavButton:hover {{
    background-color: {COLORS["bg_elevated"]};
    color: {COLORS["text_primary"]};
}}
QPushButton#NavButton[active="true"] {{
    background-color: {COLORS["bg_elevated"]};
    border: 1px solid {COLORS["accent"]};
    color: {COLORS["accent"]};
    font-weight: 700;
}}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTableWidget, QListWidget {{
    background-color: {COLORS["bg_elevated"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 6px;
    padding: 5px 8px;
    color: {COLORS["text_primary"]};
}}
QHeaderView::section {{
    background-color: {COLORS["bg_sidebar"]};
    color: {COLORS["text_secondary"]};
    padding: 6px;
    border: none;
    border-bottom: 1px solid {COLORS["border"]};
}}
QProgressBar {{
    background-color: {COLORS["bg_elevated"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 6px;
    text-align: center;
}}
QProgressBar::chunk {{
    background-color: {COLORS["cyan"]};
    border-radius: 5px;
}}
"""


def apply_v2_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor(COLORS["bg_canvas"]))
    pal.setColor(QPalette.ColorRole.WindowText, QColor(COLORS["text_primary"]))
    pal.setColor(QPalette.ColorRole.Base, QColor(COLORS["bg_elevated"]))
    pal.setColor(QPalette.ColorRole.Text, QColor(COLORS["text_primary"]))
    pal.setColor(QPalette.ColorRole.Button, QColor(COLORS["bg_elevated"]))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor(COLORS["text_primary"]))
    app.setPalette(pal)
    app.setStyleSheet(V2_QSS)
