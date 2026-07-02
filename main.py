from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication, QIcon
from PySide6.QtWidgets import QApplication

from b93torii.paths import PACKAGE_ROOT
from b93torii.settings import load_settings
from b93torii.i18n import install as install_i18n
from b93torii.ui.main_window import MainWindow
from b93torii.ui.theme import DARK_STYLESHEET


def _configure_windows_identity() -> None:
    if os.name != "nt":
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("B93.ToriiKado.Stable")
    except Exception:
        pass


_WINDOW_ICON_HANDLES: list[int] = []


def _apply_native_windows_icon(window, icon_path: Path) -> None:
    if os.name != "nt" or not icon_path.exists():
        return
    try:
        user32 = ctypes.windll.user32
        load_image = user32.LoadImageW
        load_image.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_uint]
        load_image.restype = ctypes.c_void_p
        send_message = user32.SendMessageW
        send_message.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]
        send_message.restype = ctypes.c_void_p
        handle = load_image(None, str(icon_path), 1, 0, 0, 0x0010 | 0x0040)
        if handle:
            hwnd = ctypes.c_void_p(int(window.winId()))
            send_message(hwnd, 0x0080, ctypes.c_void_p(1), handle)
            send_message(hwnd, 0x0080, ctypes.c_void_p(0), handle)
            _WINDOW_ICON_HANDLES.append(int(handle))
    except Exception:
        pass


def main() -> int:
    os.chdir(PACKAGE_ROOT)
    # Qt 6 is DPI aware by default. PassThrough keeps Windows' fractional
    # 125/150/175% scale factors instead of rounding them to a larger integer,
    # which otherwise makes the interface unnecessarily oversized on laptops.
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    _configure_windows_identity()
    app = QApplication(sys.argv)
    app.setApplicationName("Torii Kado Stable")
    app.setApplicationDisplayName("Torii Kado")
    app.setOrganizationName("B93")
    icon_path = Path(PACKAGE_ROOT) / "assets" / "app-icon.ico"
    if icon_path.exists():
        icon = QIcon(str(icon_path))
        app.setWindowIcon(icon)
    app.setStyleSheet(DARK_STYLESHEET)
    initial_settings = load_settings()
    install_i18n(app, str(initial_settings.get("ui_language", "en")))
    window = MainWindow()
    if icon_path.exists():
        window.setWindowIcon(QIcon(str(icon_path)))
    window.show()
    _apply_native_windows_icon(window, icon_path)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
