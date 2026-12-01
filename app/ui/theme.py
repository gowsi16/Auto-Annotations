"""Dark Industrial theme, palette tokens, and crisp vector icon builders."""

from __future__ import annotations

from PySide6.QtCore import QByteArray, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPalette, QPixmap
from PySide6.QtSvg import QSvgRenderer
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
    "accent": "#F59E0B",       # Industrial amber
    "accent_hover": "#FBBF24",
    "cyan": "#38BDF8",
    "emerald": "#10B981",
    "rose": "#F43F5E",
    "violet": "#A855F7",
}

DARK_INDUSTRIAL_QSS = f"""
QWidget {{
    background-color: {COLORS["bg_canvas"]};
    color: {COLORS["text_primary"]};
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
}}

QMainWindow {{
    background-color: {COLORS["bg_canvas"]};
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

QFrame#MetricCard {{
    background-color: {COLORS["bg_surface"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 8px;
}}

QFrame#MetricCard:hover {{
    border: 1px solid {COLORS["border_strong"]};
}}

QLabel#TitleLabel {{
    font-size: 20px;
    font-weight: 600;
    color: {COLORS["text_primary"]};
    background: transparent;
}}

QLabel#SubtitleLabel {{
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

QPushButton#NavButton {{
    text-align: left;
    padding: 9px 14px;
    margin: 2px 8px;
    border-radius: 6px;
    border: 1px solid transparent;
    background-color: transparent;
    color: {COLORS["text_secondary"]};
    font-weight: 500;
}}

QPushButton#NavButton:hover {{
    background-color: {COLORS["bg_elevated"]};
    color: {COLORS["text_primary"]};
}}

QPushButton#NavButton:checked {{
    background-color: {COLORS["bg_elevated"]};
    border-left: 3px solid {COLORS["accent"]};
    color: {COLORS["text_primary"]};
    font-weight: 600;
}}

QFrame#SubNavBar {{
    background-color: {COLORS["bg_sidebar"]};
    border-bottom: 1px solid {COLORS["border"]};
}}

QPushButton#SubNavButton {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 6px 12px;
    color: {COLORS["text_secondary"]};
    font-weight: 500;
    font-size: 12px;
}}

QPushButton#SubNavButton:hover {{
    background-color: {COLORS["bg_elevated"]};
    color: {COLORS["text_primary"]};
}}

QPushButton#SubNavButton:checked {{
    background-color: {COLORS["bg_elevated"]};
    border-bottom: 2px solid {COLORS["accent"]};
    color: {COLORS["text_primary"]};
    font-weight: 600;
}}

QPushButton#QuickActionButton {{
    background-color: {COLORS["bg_surface"]};
    border: 1px solid {COLORS["border_strong"]};
    border-radius: 8px;
    padding: 12px 16px;
    color: {COLORS["text_primary"]};
    font-weight: 600;
    font-size: 13px;
}}

QPushButton#QuickActionButton:hover {{
    background-color: {COLORS["bg_elevated"]};
    border-color: {COLORS["accent"]};
}}

QFrame#DatasetRoleCard {{
    background-color: {COLORS["bg_surface"]};
    border: 1px solid {COLORS["border_strong"]};
    border-radius: 10px;
}}

QPushButton {{
    background-color: {COLORS["bg_elevated"]};
    border: 1px solid {COLORS["border_strong"]};
    border-radius: 6px;
    padding: 7px 14px;
    color: {COLORS["text_primary"]};
    font-weight: 500;
}}

QPushButton:hover {{
    background-color: {COLORS["bg_hover"]};
    border-color: {COLORS["cyan"]};
}}

QPushButton:disabled {{
    color: {COLORS["text_muted"]};
    border-color: {COLORS["border"]};
    background-color: {COLORS["bg_surface"]};
}}

QPushButton#PrimaryButton {{
    background-color: {COLORS["accent"]};
    color: #0B0F14;
    border: 1px solid {COLORS["accent"]};
    font-weight: 600;
}}

QPushButton#PrimaryButton:hover {{
    background-color: {COLORS["accent_hover"]};
    border-color: {COLORS["accent_hover"]};
}}

QPushButton#SuccessButton {{
    background-color: #065F46;
    color: #ECFDF5;
    border: 1px solid {COLORS["emerald"]};
    font-weight: 600;
}}

QPushButton#SuccessButton:hover {{
    background-color: #047857;
}}

QPushButton#DangerButton {{
    background-color: #4C0519;
    color: #FFE4E6;
    border: 1px solid {COLORS["rose"]};
}}

QPushButton#DangerButton:hover {{
    background-color: #881337;
}}

QLineEdit, QTextEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background-color: {COLORS["bg_canvas"]};
    border: 1px solid {COLORS["border_strong"]};
    border-radius: 5px;
    padding: 6px 9px;
    color: {COLORS["text_primary"]};
    selection-background-color: {COLORS["cyan"]};
    selection-color: #0B0F14;
}}

QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border: 1px solid {COLORS["accent"]};
}}

QComboBox QAbstractItemView {{
    background-color: {COLORS["bg_surface"]};
    border: 1px solid {COLORS["border_strong"]};
    selection-background-color: {COLORS["bg_hover"]};
    color: {COLORS["text_primary"]};
}}

QTableWidget, QListWidget, QTreeWidget {{
    background-color: {COLORS["bg_surface"]};
    alternate-background-color: {COLORS["bg_elevated"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 6px;
    gridline-color: {COLORS["border"]};
    selection-background-color: #1E3A5F;
    selection-color: {COLORS["text_primary"]};
}}

QHeaderView::section {{
    background-color: {COLORS["bg_elevated"]};
    color: {COLORS["text_secondary"]};
    padding: 6px 8px;
    border: none;
    border-right: 1px solid {COLORS["border"]};
    border-bottom: 1px solid {COLORS["border"]};
    font-weight: 600;
    font-size: 12px;
}}

QTabWidget::pane {{
    border: 1px solid {COLORS["border"]};
    background-color: {COLORS["bg_surface"]};
    border-radius: 6px;
}}

QTabBar::tab {{
    background-color: {COLORS["bg_sidebar"]};
    color: {COLORS["text_secondary"]};
    padding: 8px 16px;
    border: 1px solid {COLORS["border"]};
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    margin-right: 2px;
}}

QTabBar::tab:selected {{
    background-color: {COLORS["bg_surface"]};
    color: {COLORS["text_primary"]};
    border-bottom: 2px solid {COLORS["accent"]};
}}

QProgressBar {{
    background-color: {COLORS["bg_canvas"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 5px;
    text-align: center;
    color: {COLORS["text_primary"]};
    height: 18px;
}}

QProgressBar::chunk {{
    background-color: {COLORS["accent"]};
    border-radius: 4px;
}}

QSplitter::handle {{
    background-color: {COLORS["border"]};
    width: 2px;
    height: 2px;
}}

QStatusBar {{
    background-color: {COLORS["bg_sidebar"]};
    color: {COLORS["text_secondary"]};
    border-top: 1px solid {COLORS["border"]};
}}

QScrollBar:vertical {{
    background: {COLORS["bg_canvas"]};
    width: 10px;
    margin: 0;
}}
QScrollBar::handle:vertical {{
    background: {COLORS["border_strong"]};
    border-radius: 5px;
    min-height: 24px;
}}
QScrollBar:horizontal {{
    background: {COLORS["bg_canvas"]};
    height: 10px;
    margin: 0;
}}
QScrollBar::handle:horizontal {{
    background: {COLORS["border_strong"]};
    border-radius: 5px;
    min-width: 24px;
}}
"""


_SVG_ICONS: dict[str, str] = {
    "home": '<path d="M3 10.5 12 3l9 7.5V20a1 1 0 0 1-1 1h-5v-6H9v6H4a1 1 0 0 1-1-1v-9.5z"/>',
    "dashboard": '<path d="M3 3h8v8H3V3zm10 0h8v5h-8V3zM3 13h8v8H3v-8zm10-3h8v11h-8V10z"/>',
    "projects": '<path d="M3 5a2 2 0 0 1 2-2h5l2 2h7a2 2 0 0 1 2 2v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5z"/>',
    "upload_dataset": '<path d="M12 15V4m0 0-4 4m4-4 4 4M4 16v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3"/>',
    "datasets": '<path d="M4 6c0-1.66 3.58-3 8-3s8 1.34 8 3-3.58 3-8 3-8-1.34-8-3zm0 4v4c0 1.66 3.58 3 8 3s8-1.34 8-3v-4c-1.72 1.24-4.7 2-8 2s-6.28-.76-8-2zm0 7v2c0 1.66 3.58 3 8 3s8-1.34 8-3v-2c-1.72 1.24-4.7 2-8 2s-6.28-.76-8-2z"/>',
    "auto_annotate": '<path d="M12 2l2.2 5.4L20 9.5l-4.5 3.9 1.4 5.8L12 16l-4.9 3.2 1.4-5.8L4 9.5l5.8-2.1L12 2z"/>',
    "reference": '<path d="M4 4h16v16H4V4zm4 10 3-3 2 2 4-4"/>',
    "ref_predict": '<path d="M12 2l2.4 5.2L20 9.5l-4.2 3.9L16.8 19 12 16.2 7.2 19l1-5.6L4 9.5l5.6-2.3L12 2z"/>',
    "review_edit": '<path d="M3 17.25V21h3.75L17.81 9.94l-3.75-3.75L3 17.25zM20.71 7.04a1 1 0 0 0 0-1.41l-2.34-2.34a1 1 0 0 0-1.41 0l-1.83 1.83 3.75 3.75 1.83-1.83z"/>',
    "studio": '<path d="M3 17.25V21h3.75L17.81 9.94l-3.75-3.75L3 17.25zM20.71 7.04a1 1 0 0 0 0-1.41l-2.34-2.34a1 1 0 0 0-1.41 0l-1.83 1.83 3.75 3.75 1.83-1.83z"/>',
    "models": '<path d="M12 2 3 7v10l9 5 9-5V7l-9-5zm0 2.3 6.7 3.7L12 11.7 5.3 8 12 4.3zM5 9.8l6 3.3v6.5l-6-3.3V9.8zm8 9.8v-6.5l6-3.3v6.5l-6 3.3z"/>',
    "pipelines": '<path d="M4 6h5v5H4V6zm11 0h5v5h-5V6zM9 8.5h6M9.5 13h5v5h-5v-5zM6.5 11v4.5h3M17.5 11v4.5h-3"/>',
    "jobs": '<path d="M4 5h16v2H4V5zm0 6h16v2H4v-2zm0 6h10v2H4v-2zm13 0 4 2.5L17 22v-5z"/>',
    "training": '<path d="M4 19h16v2H2V3h2v16zm3-4 4-5 3 3 5-7 1.6 1.2L14.2 15.8l-3-3-3.4 4.2L7 15z"/>',
    "export_dataset": '<path d="M12 3v11m0-11 4 4m-4-4-4 4M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4"/>',
    "exports": '<path d="M12 3v11m0-11 4 4m-4-4-4 4M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4"/>',
    "advanced_settings": '<path d="M4 7h16M8 4v6M4 17h16M15 14v6M4 12h16M11 9v6"/>',
    "settings": '<path d="M12 8.5A3.5 3.5 0 1 0 15.5 12 3.5 3.5 0 0 0 12 8.5zm8.94 2.5-1.82-.3a7.1 7.1 0 0 0-.6-1.45l1.08-1.5-1.41-1.41-1.5 1.08a7.1 7.1 0 0 0-1.45-.6L14.94 5h-2l-.3 1.82a7.1 7.1 0 0 0-1.45.6l-1.5-1.08-1.41 1.41 1.08 1.5a7.1 7.1 0 0 0-.6 1.45L6.94 11v2l1.82.3a7.1 7.1 0 0 0 .6 1.45l-1.08 1.5 1.41 1.41 1.5-1.08a7.1 7.1 0 0 0 1.45.6l.3 1.82h2l.3-1.82a7.1 7.1 0 0 0 1.45-.6l1.5 1.08 1.41-1.41-1.08-1.5a7.1 7.1 0 0 0 .6-1.45l1.82-.3v-2z"/>',
}


def make_svg_icon(name: str, color: str = "#CBD5E1", size: int = 18) -> QIcon:
    """Render an embedded SVG path into a crisp QIcon."""
    body = _SVG_ICONS.get(name, '<circle cx="12" cy="12" r="6"/>')
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" '
        f'fill="none" stroke="{color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
        f"{body}</svg>"
    )
    renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    pm = QPixmap(QSize(size, size))
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    renderer.render(painter)
    painter.end()
    return QIcon(pm)


def apply_dark_industrial_theme(app: QApplication) -> None:
    """Apply dark palette and global QSS to the QApplication."""
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(COLORS["bg_canvas"]))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(COLORS["text_primary"]))
    palette.setColor(QPalette.ColorRole.Base, QColor(COLORS["bg_surface"]))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(COLORS["bg_elevated"]))
    palette.setColor(QPalette.ColorRole.Text, QColor(COLORS["text_primary"]))
    palette.setColor(QPalette.ColorRole.Button, QColor(COLORS["bg_elevated"]))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(COLORS["text_primary"]))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(COLORS["cyan"]))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#0B0F14"))
    app.setPalette(palette)
    app.setStyleSheet(DARK_INDUSTRIAL_QSS)
