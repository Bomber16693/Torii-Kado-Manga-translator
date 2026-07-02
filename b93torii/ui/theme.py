from __future__ import annotations

DARK_STYLESHEET = r"""
* {
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 10.5pt;
}
QMainWindow, QDialog, QWidget {
    background: #0d1117;
    color: #e6edf3;
}
QToolTip {
    background: #202833;
    color: #f0f6fc;
    border: 1px solid #3d4754;
    padding: 5px;
}
QFrame#Sidebar {
    background: #111720;
    border-right: 1px solid #26303b;
}
QLabel#AppTitle {
    font-size: 18pt;
    font-weight: 700;
    color: #f0f6fc;
}
QLabel#SectionTitle {
    font-size: 17pt;
    font-weight: 700;
    color: #f0f6fc;
}
QLabel#Subtle, QLabel[muted="true"] {
    color: #8b949e;
}
QPushButton {
    background: #212a35;
    border: 1px solid #34404d;
    border-radius: 7px;
    color: #e6edf3;
    min-height: 30px;
    padding: 5px 12px;
}
QPushButton:hover { background: #2b3643; border-color: #536273; }
QPushButton:pressed { background: #18212b; }
QPushButton:disabled { color: #66707b; background: #161c23; border-color: #252d36; }
QPushButton[primary="true"] {
    background: #1f6feb;
    border-color: #388bfd;
    color: white;
    font-weight: 600;
}
QPushButton[primary="true"]:hover { background: #388bfd; }
QPushButton[danger="true"] { background: #3f1d22; border-color: #8e3038; color: #ffb3ba; }
QPushButton[nav="true"] {
    text-align: left;
    padding: 9px 14px;
    border: 0;
    background: transparent;
    color: #b7c0ca;
}
QPushButton[nav="true"]:hover { background: #1b2430; color: white; }
QPushButton[nav="true"][active="true"] {
    background: #243347;
    color: #ffffff;
    border-left: 3px solid #58a6ff;
    border-radius: 4px;
}
QLineEdit, QTextEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background: #0b1016;
    border: 1px solid #303b47;
    border-radius: 6px;
    color: #e6edf3;
    padding: 6px;
    selection-background-color: #1f6feb;
}
QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #58a6ff;
}
QComboBox QAbstractItemView {
    background: #161d26;
    color: #e6edf3;
    border: 1px solid #3b4754;
    selection-background-color: #1f6feb;
}
QGroupBox {
    border: 1px solid #283440;
    border-radius: 9px;
    margin-top: 12px;
    padding: 14px 10px 10px 10px;
    font-weight: 600;
}
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 5px; color: #c9d1d9; }

QGroupBox[languageAttention="true"] {
    border: 2px solid #f2cc60;
    background: #211b0c;
}
QComboBox[languageAttention="true"] {
    border: 2px solid #ffd33d;
    background: #2b230d;
}

QListWidget, QTreeWidget, QTableWidget {
    background: #0b1016;
    alternate-background-color: #101720;
    border: 1px solid #26313c;
    border-radius: 7px;
    color: #e6edf3;
    outline: 0;
}
QListWidget::item, QTreeWidget::item { padding: 5px; }
QListWidget::item:selected, QTreeWidget::item:selected { background: #1d4f83; color: white; }
QHeaderView::section {
    background: #19212b;
    color: #c9d1d9;
    border: 0;
    border-right: 1px solid #2d3742;
    padding: 7px;
}
QProgressBar {
    background: #171e27;
    border: 1px solid #2d3742;
    border-radius: 6px;
    min-height: 13px;
    text-align: center;
    color: transparent;
}
QProgressBar::chunk { background: #238636; border-radius: 5px; }
QTabWidget::pane { border: 1px solid #2a3541; border-radius: 7px; }
QTabBar::tab { background: #161d26; border: 1px solid #2a3541; padding: 7px 13px; }
QTabBar::tab:selected { background: #243347; color: white; }
QScrollBar:vertical { background: #111820; width: 13px; margin: 0; }
QScrollBar::handle:vertical { background: #3c4855; min-height: 28px; border-radius: 5px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar:horizontal { background: #111820; height: 13px; }
QScrollBar::handle:horizontal { background: #3c4855; min-width: 28px; border-radius: 5px; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
QSplitter::handle { background: #26313c; }
QStatusBar { background: #111720; color: #9da7b2; border-top: 1px solid #26313c; }

/* Compact logical-pixel mode for small laptops and high Windows DPI. */
QWidget[compactUi="true"] QPushButton {
    min-height: 25px;
    padding: 3px 8px;
    font-size: 9.4pt;
}
QWidget[compactUi="true"] QPushButton[nav="true"] { padding: 6px 10px; }
QWidget[compactUi="true"] QLabel#SectionTitle { font-size: 14.5pt; }
QWidget[compactUi="true"] QLabel#AppTitle { font-size: 16pt; }
QWidget[compactUi="true"] QLineEdit,
QWidget[compactUi="true"] QTextEdit,
QWidget[compactUi="true"] QPlainTextEdit,
QWidget[compactUi="true"] QComboBox,
QWidget[compactUi="true"] QSpinBox,
QWidget[compactUi="true"] QDoubleSpinBox { padding: 4px; }
QWidget[compactUi="true"] QGroupBox { padding: 10px 8px 8px 8px; }
"""
