"""Application-wide visual system for the standalone MZI workbench."""

from __future__ import annotations

from PyQt6.QtGui import QColor, QFont, QPalette
from PyQt6.QtWidgets import QApplication


APP_STYLESHEET = """
QWidget {
    background-color: #101518;
    color: #e8f0f2;
    font-family: "Avenir Next", "Helvetica Neue", sans-serif;
    font-size: 10px;
    letter-spacing: 0px;
}

QWidget#appHeader {
    background-color: #0b1013;
    border-bottom: 1px solid #273238;
}

QLabel#appTitle {
    color: #f3f7f8;
    font-size: 16px;
    font-weight: 700;
}

QLabel#appSubtitle {
    color: #8ea0a8;
    font-size: 9px;
}

QLabel#sectionTitle {
    color: #93a5ac;
    font-size: 9px;
    font-weight: 700;
}

QLabel#modelBadge {
    background-color: #1e292e;
    color: #9fd8c2;
    border: 1px solid #355448;
    border-radius: 4px;
    padding: 3px 7px;
    font-size: 9px;
    font-weight: 600;
}

QLabel#statusLabel {
    background-color: #0b1013;
    color: #b7c6cc;
    border: 1px solid #273238;
    border-radius: 4px;
    padding: 4px 7px;
}

QLabel[role="fieldLabel"] {
    color: #aab8bd;
    font-size: 9px;
    font-weight: 500;
}

QPushButton {
    background-color: #1a2226;
    color: #dfe8eb;
    border: 1px solid #34434a;
    border-radius: 4px;
    padding: 4px 9px;
    min-height: 20px;
    font-weight: 600;
}

QPushButton:hover {
    background-color: #222d32;
    border-color: #5c737d;
}

QPushButton:pressed {
    background-color: #11171a;
}

QPushButton:disabled {
    background-color: #151a1d;
    color: #5f6b70;
    border-color: #252d31;
}

QPushButton#primaryButton {
    background-color: #0d6170;
    color: #f5fcfd;
    border-color: #18a7be;
}

QPushButton#primaryButton:hover {
    background-color: #11788a;
}

QPushButton#presetButton {
    background-color: #4a3a17;
    color: #ffe6a5;
    border-color: #8f702e;
}

QPushButton#presetButton:hover {
    background-color: #5b471b;
}

QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit, QPlainTextEdit, QTextEdit {
    background-color: #171e22;
    color: #edf3f5;
    border: 1px solid #34434a;
    border-radius: 4px;
    padding: 3px 6px;
    selection-background-color: #0d7182;
    selection-color: #ffffff;
}

QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover, QLineEdit:hover {
    border-color: #607983;
}

QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {
    border-color: #19a7bd;
}

QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QLineEdit:disabled {
    background-color: #13181b;
    color: #626e73;
    border-color: #252d31;
}

QComboBox::drop-down {
    border: 0;
    width: 18px;
}

QComboBox QAbstractItemView {
    background-color: #171e22;
    color: #edf3f5;
    border: 1px solid #455860;
    selection-background-color: #0d7182;
}

QCheckBox {
    color: #c6d2d6;
    spacing: 5px;
}

QCheckBox::indicator {
    width: 14px;
    height: 14px;
    border: 1px solid #50636b;
    border-radius: 3px;
    background-color: #171e22;
}

QCheckBox::indicator:checked {
    background-color: #12a4ba;
    border-color: #4ad0e2;
}

QScrollArea {
    background-color: #0d1215;
    border: 1px solid #273238;
    border-radius: 4px;
}

QScrollBar:horizontal {
    background: #101518;
    height: 9px;
    margin: 0;
}

QScrollBar:vertical {
    background: #101518;
    width: 9px;
    margin: 0;
}

QScrollBar::handle:horizontal, QScrollBar::handle:vertical {
    background: #465860;
    border-radius: 4px;
    min-width: 28px;
    min-height: 28px;
}

QScrollBar::handle:hover {
    background: #647b84;
}

QScrollBar::add-line, QScrollBar::sub-line {
    width: 0;
    height: 0;
}

QTabWidget::pane {
    background-color: #090d10;
    border: 1px solid #2a373d;
    border-radius: 4px;
    top: -1px;
}

QTabBar::tab {
    background-color: #141b1f;
    color: #9eacb2;
    border: 1px solid #2a373d;
    border-bottom: 0;
    padding: 5px 10px;
    min-height: 18px;
}

QTabBar::tab:first {
    border-top-left-radius: 4px;
}

QTabBar::tab:last {
    border-top-right-radius: 4px;
}

QTabBar::tab:hover {
    color: #e5eef1;
    background-color: #1b2529;
}

QTabBar::tab:selected {
    background-color: #0d252b;
    color: #79ddeb;
    border-color: #267d8b;
    font-weight: 700;
}

QTableWidget {
    background-color: #0c1114;
    alternate-background-color: #11191d;
    color: #dce7ea;
    border: 1px solid #2a373d;
    gridline-color: #253238;
    selection-background-color: #164d58;
    selection-color: #ffffff;
}

QHeaderView::section {
    background-color: #182126;
    color: #b8c8ce;
    border: 0;
    border-right: 1px solid #2d3b41;
    border-bottom: 1px solid #2d3b41;
    padding: 4px 6px;
    font-size: 9px;
    font-weight: 700;
}

QProgressBar {
    background-color: #101518;
    color: #cfe7ec;
    border: 1px solid #273238;
    border-radius: 3px;
    text-align: center;
    min-height: 8px;
    max-height: 8px;
    font-size: 8px;
}

QProgressBar::chunk {
    background-color: #18a7be;
    border-radius: 2px;
}

QSplitter::handle {
    background-color: #2a373d;
}

QToolTip {
    background-color: #f2f5f6;
    color: #111619;
    border: 1px solid #71838a;
    padding: 4px;
}
"""


def apply_application_theme(app: QApplication) -> None:
    """Apply a stable palette and stylesheet before the main window is built."""

    app.setFont(QFont("Avenir Next", 10))
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor("#101518"))
    palette.setColor(QPalette.ColorRole.WindowText, QColor("#e8f0f2"))
    palette.setColor(QPalette.ColorRole.Base, QColor("#0c1114"))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#11191d"))
    palette.setColor(QPalette.ColorRole.Text, QColor("#e8f0f2"))
    palette.setColor(QPalette.ColorRole.Button, QColor("#1a2226"))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor("#e8f0f2"))
    palette.setColor(QPalette.ColorRole.Highlight, QColor("#0d7182"))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor("#6f7d83"))
    app.setPalette(palette)
    app.setStyleSheet(APP_STYLESHEET)
