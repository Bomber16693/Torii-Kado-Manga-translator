from __future__ import annotations

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QLabel

from b93torii.i18n import install, language_prompt, profile


def test_returning_to_english_restores_source_text() -> None:
    app = QApplication.instance() or QApplication([])
    manager = install(app, "en")
    label = QLabel("Settings")
    label.show()
    manager.refresh_all(force=True)
    manager.set_language("es")
    assert label.text() == "Ajustes"
    manager.set_language("en")
    assert label.text() == "Settings"
    label.close()


def test_profiles_have_language_specific_prompt_and_model() -> None:
    assert "únicamente español" in language_prompt("es")
    assert "日本語のみ" in language_prompt("ja")
    assert "한국어만" in language_prompt("ko")
    assert "简体中文" in language_prompt("zh-CN")
    assert profile("es").recommended_model == "qwen2.5:7b"
    assert profile("ja").recommended_model == "qwen2.5:14b"


def test_group_box_titles_translate_without_aborting_refresh() -> None:
    from PySide6.QtWidgets import QGroupBox
    app = QApplication.instance() or QApplication([])
    manager = install(app, "en")
    group = QGroupBox("Interface and translation language")
    group.show()
    manager.refresh_all(force=True)
    manager.set_language("es")
    assert group.title() == "Idioma de interfaz y traducción"
    manager.set_language("en")
    assert group.title() == "Interface and translation language"
    group.close()


def test_full_settings_save_retranslates_main_window(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("B93_TORII_DATA_ROOT", str(tmp_path / "data"))
    from b93torii.ui.main_window import MainWindow
    app = QApplication.instance() or QApplication([])
    manager = install(app, "en")
    window = MainWindow()
    window.show()
    app.processEvents()

    spanish = window.settings_page.interface_language.findData("es")
    window.settings_page.interface_language.setCurrentIndex(spanish)
    window.settings_page.save()
    app.processEvents()
    manager.refresh_all(force=True)
    assert window.nav_buttons[0].text() == "Biblioteca de manga"
    assert window.settings_page.language_group.title() == "Idioma de interfaz y traducción"

    english = window.settings_page.interface_language.findData("en")
    window.settings_page.interface_language.setCurrentIndex(english)
    window.settings_page.save()
    app.processEvents()
    manager.refresh_all(force=True)
    assert window.nav_buttons[0].text() == "Manga Library"
    assert window.settings_page.language_group.title() == "Interface and translation language"
    window.close()
