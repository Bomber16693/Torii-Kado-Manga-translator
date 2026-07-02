from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, Qt

from ..i18n import LANGUAGES, profile

from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .responsive import fit_dialog_to_screen


class LanguageDialog(QDialog):
    def __init__(self, current_code: str, has_project: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Select language")
        fit_dialog_to_screen(self, QSize(610, 570), QSize(420, 340))
        self._current_code = current_code if current_code in LANGUAGES else "en"

        root = QVBoxLayout(self)
        title = QLabel("Interface and translation language")
        title.setObjectName("SectionTitle")
        root.addWidget(title)
        info = QLabel(
            "Changing language updates the interface, default translation target, localisation prompt and compatible local model profile. "
            "Technical diagnostic output may remain in English so errors can be searched accurately."
        )
        info.setWordWrap(True)
        info.setProperty("muted", True)
        root.addWidget(info)

        self.search = QLineEdit()
        self.search.setPlaceholderText("Search languages…")
        self.search.textChanged.connect(self._filter)
        root.addWidget(self.search)

        self.list = QListWidget()
        self.list.setAlternatingRowColors(True)
        for code, item in LANGUAGES.items():
            row = QListWidgetItem(f"{item.native_name}    ·    {item.english_name}")
            row.setData(Qt.ItemDataRole.UserRole, code)
            row.setToolTip(f"{item.target_name} ({item.target_code})\n{item.recommended_model}")
            self.list.addItem(row)
            if code == self._current_code:
                self.list.setCurrentItem(row)
        self.list.itemDoubleClicked.connect(lambda _item: self.accept())
        root.addWidget(self.list, 1)

        self.profile_label = QLabel()
        self.profile_label.setWordWrap(True)
        self.profile_label.setProperty("muted", True)
        root.addWidget(self.profile_label)
        self.list.currentItemChanged.connect(lambda _current, _previous: self._update_profile())

        self.apply_to_project = QCheckBox("Also use this as the translation language for the current project")
        self.apply_to_project.setChecked(has_project)
        self.apply_to_project.setVisible(has_project)
        root.addWidget(self.apply_to_project)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Ok)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Apply language")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self._update_profile()

    def _filter(self, value: str) -> None:
        needle = value.strip().casefold()
        first_visible = None
        for index in range(self.list.count()):
            item = self.list.item(index)
            code = str(item.data(Qt.ItemDataRole.UserRole))
            lang = profile(code)
            visible = not needle or needle in lang.native_name.casefold() or needle in lang.english_name.casefold() or needle in code.casefold()
            item.setHidden(not visible)
            if visible and first_visible is None:
                first_visible = item
        if self.list.currentItem() is None or self.list.currentItem().isHidden():
            self.list.setCurrentItem(first_visible)

    def _update_profile(self) -> None:
        lang = profile(self.selected_code())
        self.profile_label.setText(
            f"Translation target: {lang.target_name} ({lang.target_code})\n"
            f"Recommended local model: {lang.recommended_model}"
        )

    def selected_code(self) -> str:
        item = self.list.currentItem()
        return str(item.data(Qt.ItemDataRole.UserRole)) if item else self._current_code

    def apply_to_current_project(self) -> bool:
        return self.apply_to_project.isVisible() and self.apply_to_project.isChecked()


class ProjectTranslationGuideDialog(QDialog):
    """Edit project-specific context, fixed terminology and localisation style."""

    def __init__(
        self,
        context: str,
        glossary: str,
        prompt: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Project translation guide")
        fit_dialog_to_screen(self, QSize(760, 700), QSize(500, 420))

        root = QVBoxLayout(self)
        title = QLabel("Project translation guide")
        title.setObjectName("SectionTitle")
        root.addWidget(title)
        info = QLabel(
            "Use this guide to keep character names, relationships, recurring terms, honorific choices and dialogue tone consistent across the volume. "
            "It is sent as context to the local translation model and does not alter the original pages."
        )
        info.setWordWrap(True)
        info.setProperty("muted", True)
        root.addWidget(info)

        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)

        self.context_edit = QTextEdit()
        self.context_edit.setPlainText(context)
        self.context_edit.setPlaceholderText(
            "Story premise, character relationships, who is speaking, preferred honorific treatment and important prior events…"
        )
        self.context_edit.setMinimumHeight(130)
        form.addRow("Story and characters", self.context_edit)

        self.glossary_edit = QTextEdit()
        self.glossary_edit.setPlainText(glossary)
        self.glossary_edit.setPlaceholderText(
            "One fixed name or term per line, for example:\n"
            "ダラさん = Dara-san\n"
            "立入禁止 = Keep Out\n"
            "Use 'Grandpa', not 'old man'"
        )
        self.glossary_edit.setMinimumHeight(130)
        form.addRow("Names and terminology", self.glossary_edit)

        self.prompt_edit = QTextEdit()
        self.prompt_edit.setPlainText(prompt)
        self.prompt_edit.setPlaceholderText(
            "Localisation style, for example: natural conversational English; preserve jokes and character voice; avoid literal Japanese sentence order."
        )
        self.prompt_edit.setMinimumHeight(110)
        form.addRow("Dialogue and style guidance", self.prompt_edit)
        root.addLayout(form, 1)

        note = QLabel(
            "Tip: keep glossary entries short and unambiguous. Retranslate selected pages after changing the guide to update only the affected dialogue."
        )
        note.setWordWrap(True)
        note.setProperty("muted", True)
        root.addWidget(note)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Save)
        buttons.button(QDialogButtonBox.StandardButton.Save).setText("Save guide")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def values(self) -> dict[str, str]:
        return {
            "context": self.context_edit.toPlainText().strip(),
            "glossary": self.glossary_edit.toPlainText().strip(),
            "prompt": self.prompt_edit.toPlainText().strip(),
        }


class NewProjectDialog(QDialog):
    def __init__(self, settings: dict, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Create manga project")
        fit_dialog_to_screen(self, QSize(720, 650), QSize(460, 360))
        self._settings = settings

        outer = QVBoxLayout(self)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content_widget = QWidget()
        layout = QVBoxLayout(content_widget)
        title = QLabel("Translate a manga folder or archive")
        title.setObjectName("SectionTitle")
        layout.addWidget(title)
        info = QLabel(
            "Choose a top-level manga/chapter folder or select a single image, PDF, ZIP, CBZ, RAR or CBR file. "
            "Nested images are imported in natural filename order and the original source is never modified."
        )
        info.setWordWrap(True)
        info.setProperty("muted", True)
        layout.addWidget(info)

        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        self.folder_edit = QLineEdit()
        self.folder_edit.setReadOnly(True)
        browse_folder = QPushButton("Folder…")
        browse_folder.clicked.connect(self._browse_folder)
        browse_file = QPushButton("File…")
        browse_file.clicked.connect(self._browse_file)
        folder_row = QHBoxLayout()
        folder_row.addWidget(self.folder_edit, 1)
        folder_row.addWidget(browse_folder)
        folder_row.addWidget(browse_file)
        folder_container = QWidget()
        folder_container.setLayout(folder_row)
        form.addRow("Manga source", folder_container)

        self.name_edit = QLineEdit()
        form.addRow("Project name", self.name_edit)
        self.language_code = QLineEdit(str(settings.get("target_language_code", "ENG")))
        self.language_name = QLineEdit(str(settings.get("target_language_name", "English")))
        language_row = QHBoxLayout()
        language_row.addWidget(self.language_code)
        language_row.addWidget(self.language_name)
        language_container = QWidget()
        language_container.setLayout(language_row)
        form.addRow("Language code / name", language_container)

        self.context_edit = QTextEdit()
        self.context_edit.setPlaceholderText(
            "Character names, relationships, honorific choices, recurring terms and story information used for consistency…"
        )
        self.context_edit.setMinimumHeight(78)
        form.addRow("Manga context", self.context_edit)

        self.glossary_edit = QTextEdit()
        self.glossary_edit.setPlaceholderText(
            "Fixed names and recurring terms, one per line, for example: ダラさん = Dara-san"
        )
        self.glossary_edit.setMinimumHeight(70)
        form.addRow("Names and terminology", self.glossary_edit)

        self.prompt_edit = QTextEdit()
        self.prompt_edit.setPlaceholderText("Optional translation style instructions for this manga…")
        self.prompt_edit.setMinimumHeight(62)
        form.addRow("Extra guidance", self.prompt_edit)

        self.bubbles_only = QCheckBox("Translate speech bubbles only")
        self.bubbles_only.setChecked(bool(settings.get("bubbles_only", False)))
        self.clean_only = QCheckBox("Remove detected text without translating")
        options_row = QVBoxLayout()
        options_row.addWidget(self.bubbles_only)
        options_row.addWidget(self.clean_only)
        options_container = QWidget()
        options_container.setLayout(options_row)
        form.addRow("Options", options_container)
        layout.addLayout(form)

        note = QLabel(
            "The original pages are copied into the project. Automatic translations and later manual corrections are stored separately, "
            "so the source manga is never overwritten."
        )
        note.setWordWrap(True)
        note.setProperty("muted", True)
        layout.addWidget(note)
        layout.addStretch(1)

        self.scroll.setWidget(content_widget)
        outer.addWidget(self.scroll, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Ok)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Create and translate")
        buttons.accepted.connect(self._validate)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)

    def _set_source(self, value: str) -> None:
        if not value:
            return
        source = Path(value)
        self.folder_edit.setText(str(source))
        if not self.name_edit.text().strip():
            self.name_edit.setText(source.stem if source.is_file() else source.name)

    def _browse_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Choose manga folder", str(Path.home()))
        self._set_source(folder)

    def _browse_file(self) -> None:
        filename, _selected_filter = QFileDialog.getOpenFileName(
            self,
            "Choose manga file",
            str(Path.home()),
            "Manga sources (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff *.pdf *.zip *.cbz *.rar *.cbr);;All files (*)",
        )
        self._set_source(filename)

    # Compatibility for older UI tests and extensions that called the former
    # single folder browse slot directly.
    def _browse(self) -> None:
        self._browse_folder()

    def _validate(self) -> None:
        source = Path(self.folder_edit.text().strip())
        supported = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".pdf", ".zip", ".cbz", ".rar", ".cbr"}
        if not source.is_dir() and not (source.is_file() and source.suffix.casefold() in supported):
            self.folder_edit.setFocus()
            return
        if not self.name_edit.text().strip():
            self.name_edit.setText((source.stem if source.is_file() else source.name) or "Untitled Manga")
        self.accept()

    def values(self) -> dict:
        return {
            "folder": self.folder_edit.text().strip(),
            "name": self.name_edit.text().strip(),
            "target_language_code": self.language_code.text().strip().upper() or "ENG",
            "target_language_name": self.language_name.text().strip() or "English",
            "context": self.context_edit.toPlainText().strip(),
            "glossary": self.glossary_edit.toPlainText().strip(),
            "prompt": self.prompt_edit.toPlainText().strip(),
            "bubbles_only": self.bubbles_only.isChecked(),
            "clean_only": self.clean_only.isChecked(),
        }
