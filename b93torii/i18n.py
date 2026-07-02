from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Iterable

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication,
    QAbstractButton,
    QComboBox,
    QGroupBox,
    QLabel,
    QLineEdit,
    QTabWidget,
    QTextEdit,
    QWidget,
)


@dataclass(frozen=True)
class LanguageProfile:
    code: str
    english_name: str
    native_name: str
    target_code: str
    target_name: str
    rotating_word: str
    recommended_model: str = "huihui_ai/qwen3-abliterated:8b-v2-q4_K_M"
    model_config: str = "qwen2"

    @property
    def display_name(self) -> str:
        return f"{self.native_name} — {self.english_name}"


LANGUAGES: dict[str, LanguageProfile] = {
    "en": LanguageProfile("en", "English", "English", "ENG", "English", "Language", "huihui_ai/qwen3-abliterated:8b-v2-q4_K_M"),
    "es": LanguageProfile("es", "Spanish", "Español", "ESP", "Spanish", "Idioma", "qwen2.5:7b"),
    "fr": LanguageProfile("fr", "French", "Français", "FRA", "French", "Langue", "qwen2.5:7b"),
    "de": LanguageProfile("de", "German", "Deutsch", "DEU", "German", "Sprache", "qwen2.5:7b"),
    "it": LanguageProfile("it", "Italian", "Italiano", "ITA", "Italian", "Lingua", "qwen2.5:7b"),
    "pt-BR": LanguageProfile("pt-BR", "Portuguese (Brazil)", "Português (Brasil)", "PTB", "Brazilian Portuguese", "Idioma", "qwen2.5:7b"),
    "ru": LanguageProfile("ru", "Russian", "Русский", "RUS", "Russian", "Язык", "qwen2.5:14b"),
    "ja": LanguageProfile("ja", "Japanese", "日本語", "JPN", "Japanese", "言語", "qwen2.5:14b"),
    "ko": LanguageProfile("ko", "Korean", "한국어", "KOR", "Korean", "언어", "qwen2.5:14b"),
    "zh-CN": LanguageProfile("zh-CN", "Chinese (Simplified)", "简体中文", "CHS", "Simplified Chinese", "语言", "qwen2.5:14b"),
}


# The normal UI is translated from stable English source strings. Anything not in a
# language pack deliberately falls back to English so a missing translation never
# breaks a control or hides a technical error.
TRANSLATIONS: dict[str, dict[str, str]] = {
    "es": {
        "Manga Library": "Biblioteca de manga", "Current Project": "Proyecto actual", "Text Translator": "Traductor de texto", "Settings": "Ajustes", "Diagnostics": "Diagnóstico",
        "＋ New manga project": "＋ Nuevo proyecto de manga", "LOCAL ONLY\nNo cloud account required": "SOLO LOCAL\nNo se requiere cuenta en la nube",
        "Manga library": "Biblioteca de manga", "Translate complete folders, resume projects, and review only the pages that need corrections.": "Traduce carpetas completas, reanuda proyectos y revisa solo las páginas que necesitan correcciones.",
        "New manga project": "Nuevo proyecto de manga", "Refresh": "Actualizar", "Delete selected": "Eliminar selección", "Open selected project": "Abrir proyecto seleccionado",
        "Select a page": "Selecciona una página", "No translated page is available": "No hay una página traducida disponible", "The page image could not be opened": "No se pudo abrir la imagen de la página",
        "← Library": "← Biblioteca", "Project": "Proyecto", "Open project folder": "Abrir carpeta del proyecto", "Rebuild ZIP and PDF": "Reconstruir ZIP y PDF", "Translate complete manga": "Traducir manga completo", "Cancel": "Cancelar", "Ready": "Listo",
        "Show": "Mostrar", "All pages": "Todas las páginas", "Unreviewed": "Sin revisar", "Edited": "Editadas", "Approved": "Aprobadas", "Needs FIX": "Necesitan CORRECCIÓN", "Failed": "Fallidas", "Skipped": "Omitidas",
        "Select visible": "Seleccionar visibles", "Skip": "Omitir", "Include": "Incluir", "Remove": "Eliminar", "Page preview": "Vista previa", "Correction editor": "Editor de correcciones", "Hold original": "Mantener original", "← Previous": "← Anterior", "Next →": "Siguiente →", "Delete project": "Eliminar proyecto",
        "Local text translator": "Traductor de texto local", "Translate copied dialogue or notes with the same private Ollama model used for manga pages.": "Traduce diálogos o notas copiados con el mismo modelo privado de Ollama usado para las páginas de manga.", "Translate locally": "Traducir localmente",
        "Local AI settings": "Ajustes de IA local", "All processing remains on this computer. The app does not add moderation or content filtering.": "Todo el procesamiento permanece en este equipo. La aplicación no añade moderación ni filtros de contenido.",
        "Ollama translation model": "Modelo de traducción de Ollama", "Ollama URL": "URL de Ollama", "Model": "Modelo", "Refresh models": "Actualizar modelos", "Pull / install model": "Descargar / instalar modelo", "Add model": "Añadir modelo", "Default translation guidance": "Guía de traducción predeterminada",
        "Manga OCR and image processing": "OCR y procesamiento de imagen de manga", "Backend folder": "Carpeta del backend", "Browse…": "Examinar…", "Use NVIDIA GPU acceleration": "Usar aceleración GPU de NVIDIA", "Processing": "Procesamiento", "Renderer": "Renderizador", "OCR model": "Modelo OCR", "Inpainter": "Rellenado", "Detection resolution": "Resolución de detección", "Inpainting resolution": "Resolución de reconstrucción", "Final output render": "Renderizado final", "Optional font file": "Archivo de fuente opcional",
        "Project defaults": "Valores predeterminados del proyecto", "Language code": "Código de idioma", "Language name": "Nombre del idioma", "PDF import DPI": "DPI de importación PDF", "Correction editor controls": "Controles del editor", "Save settings": "Guardar ajustes",
        "Select a page to edit": "Selecciona una página para editar", "Erase brush": "Pincel de borrado", "Select / resize boxes": "Seleccionar / redimensionar cuadros", "Brush": "Pincel", "Apply erase": "Aplicar borrado", "Undo": "Deshacer", "CHECK PAGE": "COMPROBAR PÁGINA", "FIX PAGE": "CORREGIR PÁGINA", "Panel layout": "Diseño de paneles", "Reset panels": "Restablecer paneles",
        "Text and box settings": "Ajustes de texto y cuadro", "Editable text boxes on this page": "Cuadros de texto editables de esta página", "Page self-check": "Autocomprobación de página", "Save and review": "Guardar y revisar", "Translate / rewrite selected box with AI": "Traducir / reescribir cuadro seleccionado con IA", "Add font…": "Añadir fuente…", "Auto-fit: shrink only when required": "Autoajuste: reducir solo si es necesario", "Add new text box": "Añadir nuevo cuadro de texto", "Edit selected text": "Editar texto seleccionado", "Apply changes": "Aplicar cambios", "Save corrected page": "Guardar página corregida", "Approve without changes": "Aprobar sin cambios", "Restore automatic translation": "Restaurar traducción automática",
        "Select language": "Seleccionar idioma", "Search languages…": "Buscar idiomas…", "Apply language": "Aplicar idioma", "Cancel": "Cancelar", "Also use this as the translation language for the current project": "Usar también como idioma de traducción del proyecto actual", "Interface and translation language": "Idioma de interfaz y traducción", "Recommended local model": "Modelo local recomendado",
        "Run diagnostics": "Ejecutar diagnóstico", "Open application data": "Abrir datos de la aplicación", "Open logs": "Abrir registros", "Diagnostics": "Diagnóstico",
    },
    "fr": {
        "Manga Library": "Bibliothèque manga", "Current Project": "Projet actuel", "Text Translator": "Traducteur de texte", "Settings": "Paramètres", "Diagnostics": "Diagnostic",
        "＋ New manga project": "＋ Nouveau projet manga", "LOCAL ONLY\nNo cloud account required": "100 % LOCAL\nAucun compte cloud requis",
        "Manga library": "Bibliothèque manga", "Translate complete folders, resume projects, and review only the pages that need corrections.": "Traduisez des dossiers complets, reprenez des projets et révisez uniquement les pages à corriger.",
        "New manga project": "Nouveau projet manga", "Refresh": "Actualiser", "Delete selected": "Supprimer la sélection", "Open selected project": "Ouvrir le projet sélectionné", "Select a page": "Sélectionnez une page",
        "← Library": "← Bibliothèque", "Project": "Projet", "Open project folder": "Ouvrir le dossier du projet", "Rebuild ZIP and PDF": "Reconstruire ZIP et PDF", "Translate complete manga": "Traduire le manga complet", "Cancel": "Annuler", "Ready": "Prêt",
        "Show": "Afficher", "All pages": "Toutes les pages", "Unreviewed": "Non révisées", "Edited": "Modifiées", "Approved": "Approuvées", "Needs FIX": "À CORRIGER", "Failed": "Échouées", "Skipped": "Ignorées", "Select visible": "Sélectionner les visibles", "Skip": "Ignorer", "Include": "Inclure", "Remove": "Supprimer",
        "Page preview": "Aperçu de la page", "Correction editor": "Éditeur de correction", "Hold original": "Maintenir l’original", "← Previous": "← Précédente", "Next →": "Suivante →", "Delete project": "Supprimer le projet",
        "Local text translator": "Traducteur de texte local", "Translate locally": "Traduire localement", "Local AI settings": "Paramètres IA locale", "All processing remains on this computer. The app does not add moderation or content filtering.": "Tout le traitement reste sur cet ordinateur. L’application n’ajoute ni modération ni filtrage de contenu.",
        "Ollama translation model": "Modèle de traduction Ollama", "Ollama URL": "URL Ollama", "Model": "Modèle", "Refresh models": "Actualiser les modèles", "Pull / install model": "Télécharger / installer le modèle", "Add model": "Ajouter un modèle", "Default translation guidance": "Consignes de traduction par défaut",
        "Manga OCR and image processing": "OCR manga et traitement d’image", "Backend folder": "Dossier du moteur", "Browse…": "Parcourir…", "Use NVIDIA GPU acceleration": "Utiliser l’accélération GPU NVIDIA", "Processing": "Traitement", "Renderer": "Moteur de rendu", "OCR model": "Modèle OCR", "Inpainter": "Inpainting", "Detection resolution": "Résolution de détection", "Inpainting resolution": "Résolution d’inpainting", "Final output render": "Rendu final", "Optional font file": "Fichier de police facultatif",
        "Project defaults": "Valeurs par défaut du projet", "Language code": "Code de langue", "Language name": "Nom de la langue", "PDF import DPI": "DPI d’import PDF", "Correction editor controls": "Commandes de l’éditeur", "Save settings": "Enregistrer les paramètres",
        "Select a page to edit": "Sélectionnez une page à modifier", "Erase brush": "Pinceau d’effacement", "Select / resize boxes": "Sélectionner / redimensionner", "Brush": "Pinceau", "Apply erase": "Appliquer l’effacement", "Undo": "Annuler", "CHECK PAGE": "VÉRIFIER LA PAGE", "FIX PAGE": "CORRIGER LA PAGE", "Panel layout": "Disposition des panneaux", "Reset panels": "Réinitialiser les panneaux",
        "Text and box settings": "Paramètres du texte et du cadre", "Editable text boxes on this page": "Zones de texte modifiables sur cette page", "Page self-check": "Autovérification de la page", "Save and review": "Enregistrer et réviser", "Translate / rewrite selected box with AI": "Traduire / reformuler la zone avec l’IA", "Add font…": "Ajouter une police…", "Auto-fit: shrink only when required": "Ajustement auto : réduire seulement si nécessaire", "Add new text box": "Ajouter une zone de texte", "Edit selected text": "Modifier le texte sélectionné", "Apply changes": "Appliquer les modifications", "Save corrected page": "Enregistrer la page corrigée", "Approve without changes": "Approuver sans modification", "Restore automatic translation": "Restaurer la traduction automatique",
        "Select language": "Choisir la langue", "Search languages…": "Rechercher une langue…", "Apply language": "Appliquer la langue", "Also use this as the translation language for the current project": "Utiliser aussi cette langue pour le projet actuel", "Interface and translation language": "Langue de l’interface et de traduction", "Recommended local model": "Modèle local recommandé", "Run diagnostics": "Lancer le diagnostic", "Open application data": "Ouvrir les données de l’application", "Open logs": "Ouvrir les journaux",
    },
    "de": {
        "Manga Library": "Manga-Bibliothek", "Current Project": "Aktuelles Projekt", "Text Translator": "Textübersetzer", "Settings": "Einstellungen", "Diagnostics": "Diagnose",
        "＋ New manga project": "＋ Neues Manga-Projekt", "LOCAL ONLY\nNo cloud account required": "NUR LOKAL\nKein Cloud-Konto erforderlich", "Manga library": "Manga-Bibliothek", "New manga project": "Neues Manga-Projekt", "Refresh": "Aktualisieren", "Delete selected": "Auswahl löschen", "Open selected project": "Ausgewähltes Projekt öffnen",
        "← Library": "← Bibliothek", "Project": "Projekt", "Open project folder": "Projektordner öffnen", "Rebuild ZIP and PDF": "ZIP und PDF neu erstellen", "Translate complete manga": "Gesamten Manga übersetzen", "Cancel": "Abbrechen", "Ready": "Bereit", "Show": "Anzeigen", "All pages": "Alle Seiten", "Unreviewed": "Ungeprüft", "Edited": "Bearbeitet", "Approved": "Freigegeben", "Needs FIX": "MUSS KORRIGIERT WERDEN", "Failed": "Fehlgeschlagen", "Skipped": "Übersprungen", "Select visible": "Sichtbare auswählen", "Skip": "Überspringen", "Include": "Einbeziehen", "Remove": "Entfernen", "Page preview": "Seitenvorschau", "Correction editor": "Korrektureditor", "Hold original": "Original halten", "← Previous": "← Zurück", "Next →": "Weiter →", "Delete project": "Projekt löschen",
        "Local text translator": "Lokaler Textübersetzer", "Translate locally": "Lokal übersetzen", "Local AI settings": "Lokale KI-Einstellungen", "Ollama translation model": "Ollama-Übersetzungsmodell", "Model": "Modell", "Refresh models": "Modelle aktualisieren", "Pull / install model": "Modell laden / installieren", "Default translation guidance": "Standard-Übersetzungsanweisung", "Manga OCR and image processing": "Manga-OCR und Bildverarbeitung", "Backend folder": "Backend-Ordner", "Browse…": "Durchsuchen…", "Use NVIDIA GPU acceleration": "NVIDIA-GPU-Beschleunigung verwenden", "Processing": "Verarbeitung", "Renderer": "Renderer", "OCR model": "OCR-Modell", "Inpainter": "Inpainting", "Detection resolution": "Erkennungsauflösung", "Inpainting resolution": "Inpainting-Auflösung", "Final output render": "Endausgabe", "Optional font file": "Optionale Schriftdatei", "Project defaults": "Projektstandards", "Language code": "Sprachcode", "Language name": "Sprachname", "PDF import DPI": "PDF-Import-DPI", "Correction editor controls": "Korrektureditor-Steuerung", "Save settings": "Einstellungen speichern",
        "Erase brush": "Löschpinsel", "Select / resize boxes": "Felder auswählen / skalieren", "Apply erase": "Löschen anwenden", "Undo": "Rückgängig", "CHECK PAGE": "SEITE PRÜFEN", "FIX PAGE": "SEITE REPARIEREN", "Panel layout": "Panel-Layout", "Reset panels": "Panels zurücksetzen", "Text and box settings": "Text- und Feldeinstellungen", "Editable text boxes on this page": "Bearbeitbare Textfelder auf dieser Seite", "Page self-check": "Seitenprüfung", "Save and review": "Speichern und prüfen", "Add font…": "Schrift hinzufügen…", "Add new text box": "Neues Textfeld", "Edit selected text": "Ausgewählten Text bearbeiten", "Apply changes": "Änderungen anwenden", "Save corrected page": "Korrigierte Seite speichern", "Approve without changes": "Ohne Änderungen freigeben", "Restore automatic translation": "Automatische Übersetzung wiederherstellen",
        "Select language": "Sprache auswählen", "Search languages…": "Sprachen suchen…", "Apply language": "Sprache anwenden", "Also use this as the translation language for the current project": "Auch als Übersetzungssprache für das aktuelle Projekt verwenden", "Interface and translation language": "Oberflächen- und Übersetzungssprache", "Recommended local model": "Empfohlenes lokales Modell", "Run diagnostics": "Diagnose starten", "Open application data": "Anwendungsdaten öffnen", "Open logs": "Protokolle öffnen",
    },
    "it": {
        "Manga Library": "Libreria manga", "Current Project": "Progetto attuale", "Text Translator": "Traduttore di testo", "Settings": "Impostazioni", "Diagnostics": "Diagnostica", "＋ New manga project": "＋ Nuovo progetto manga", "LOCAL ONLY\nNo cloud account required": "SOLO LOCALE\nNessun account cloud richiesto", "Manga library": "Libreria manga", "New manga project": "Nuovo progetto manga", "Refresh": "Aggiorna", "Delete selected": "Elimina selezionati", "Open selected project": "Apri progetto selezionato", "← Library": "← Libreria", "Project": "Progetto", "Open project folder": "Apri cartella progetto", "Rebuild ZIP and PDF": "Ricrea ZIP e PDF", "Translate complete manga": "Traduci manga completo", "Cancel": "Annulla", "Ready": "Pronto", "Show": "Mostra", "All pages": "Tutte le pagine", "Unreviewed": "Non revisionate", "Edited": "Modificate", "Approved": "Approvate", "Needs FIX": "DA CORREGGERE", "Failed": "Non riuscite", "Skipped": "Saltate", "Select visible": "Seleziona visibili", "Skip": "Salta", "Include": "Includi", "Remove": "Rimuovi", "Page preview": "Anteprima pagina", "Correction editor": "Editor correzioni", "Hold original": "Tieni originale", "← Previous": "← Precedente", "Next →": "Successiva →", "Delete project": "Elimina progetto", "Local text translator": "Traduttore di testo locale", "Translate locally": "Traduci localmente", "Local AI settings": "Impostazioni IA locale", "Ollama translation model": "Modello di traduzione Ollama", "Model": "Modello", "Refresh models": "Aggiorna modelli", "Pull / install model": "Scarica / installa modello", "Default translation guidance": "Istruzioni di traduzione predefinite", "Manga OCR and image processing": "OCR manga e elaborazione immagini", "Backend folder": "Cartella backend", "Browse…": "Sfoglia…", "Use NVIDIA GPU acceleration": "Usa accelerazione GPU NVIDIA", "Processing": "Elaborazione", "Renderer": "Renderer", "OCR model": "Modello OCR", "Inpainter": "Inpainting", "Final output render": "Rendering finale", "Optional font file": "File font opzionale", "Project defaults": "Predefiniti progetto", "Language code": "Codice lingua", "Language name": "Nome lingua", "Correction editor controls": "Controlli editor", "Save settings": "Salva impostazioni", "Erase brush": "Pennello cancella", "Select / resize boxes": "Seleziona / ridimensiona riquadri", "Apply erase": "Applica cancellazione", "Undo": "Annulla", "CHECK PAGE": "CONTROLLA PAGINA", "FIX PAGE": "CORREGGI PAGINA", "Reset panels": "Ripristina pannelli", "Text and box settings": "Impostazioni testo e riquadro", "Editable text boxes on this page": "Riquadri di testo modificabili in questa pagina", "Add font…": "Aggiungi font…", "Add new text box": "Aggiungi riquadro di testo", "Edit selected text": "Modifica testo selezionato", "Apply changes": "Applica modifiche", "Save corrected page": "Salva pagina corretta", "Approve without changes": "Approva senza modifiche", "Restore automatic translation": "Ripristina traduzione automatica", "Select language": "Seleziona lingua", "Search languages…": "Cerca lingue…", "Apply language": "Applica lingua", "Also use this as the translation language for the current project": "Usa anche come lingua di traduzione del progetto attuale", "Interface and translation language": "Lingua interfaccia e traduzione", "Recommended local model": "Modello locale consigliato", "Run diagnostics": "Esegui diagnostica", "Open application data": "Apri dati applicazione", "Open logs": "Apri registri",
    },
    "pt-BR": {
        "Manga Library": "Biblioteca de mangá", "Current Project": "Projeto atual", "Text Translator": "Tradutor de texto", "Settings": "Configurações", "Diagnostics": "Diagnóstico", "＋ New manga project": "＋ Novo projeto de mangá", "LOCAL ONLY\nNo cloud account required": "SOMENTE LOCAL\nNenhuma conta na nuvem necessária", "Manga library": "Biblioteca de mangá", "New manga project": "Novo projeto de mangá", "Refresh": "Atualizar", "Delete selected": "Excluir selecionados", "Open selected project": "Abrir projeto selecionado", "← Library": "← Biblioteca", "Project": "Projeto", "Open project folder": "Abrir pasta do projeto", "Rebuild ZIP and PDF": "Recriar ZIP e PDF", "Translate complete manga": "Traduzir mangá completo", "Cancel": "Cancelar", "Ready": "Pronto", "Show": "Mostrar", "All pages": "Todas as páginas", "Unreviewed": "Não revisadas", "Edited": "Editadas", "Approved": "Aprovadas", "Needs FIX": "PRECISA CORRIGIR", "Failed": "Falharam", "Skipped": "Ignoradas", "Select visible": "Selecionar visíveis", "Skip": "Ignorar", "Include": "Incluir", "Remove": "Remover", "Page preview": "Prévia da página", "Correction editor": "Editor de correção", "Hold original": "Segurar original", "← Previous": "← Anterior", "Next →": "Próxima →", "Delete project": "Excluir projeto", "Local text translator": "Tradutor de texto local", "Translate locally": "Traduzir localmente", "Local AI settings": "Configurações de IA local", "Ollama translation model": "Modelo de tradução Ollama", "Model": "Modelo", "Refresh models": "Atualizar modelos", "Pull / install model": "Baixar / instalar modelo", "Default translation guidance": "Orientação de tradução padrão", "Manga OCR and image processing": "OCR de mangá e processamento de imagem", "Backend folder": "Pasta do backend", "Browse…": "Procurar…", "Use NVIDIA GPU acceleration": "Usar aceleração de GPU NVIDIA", "Processing": "Processamento", "OCR model": "Modelo OCR", "Final output render": "Renderização final", "Optional font file": "Arquivo de fonte opcional", "Project defaults": "Padrões do projeto", "Language code": "Código do idioma", "Language name": "Nome do idioma", "PDF import DPI": "DPI de importação do PDF", "Correction editor controls": "Controles do editor", "Save settings": "Salvar configurações", "Erase brush": "Pincel de apagar", "Select / resize boxes": "Selecionar / redimensionar caixas", "Apply erase": "Aplicar apagamento", "Undo": "Desfazer", "CHECK PAGE": "VERIFICAR PÁGINA", "FIX PAGE": "CORRIGIR PÁGINA", "Reset panels": "Redefinir painéis", "Text and box settings": "Configurações de texto e caixa", "Editable text boxes on this page": "Caixas de texto editáveis nesta página", "Add font…": "Adicionar fonte…", "Add new text box": "Adicionar nova caixa de texto", "Edit selected text": "Editar texto selecionado", "Apply changes": "Aplicar alterações", "Save corrected page": "Salvar página corrigida", "Approve without changes": "Aprovar sem alterações", "Restore automatic translation": "Restaurar tradução automática", "Select language": "Selecionar idioma", "Search languages…": "Pesquisar idiomas…", "Apply language": "Aplicar idioma", "Also use this as the translation language for the current project": "Também usar como idioma de tradução do projeto atual", "Interface and translation language": "Idioma da interface e tradução", "Recommended local model": "Modelo local recomendado", "Run diagnostics": "Executar diagnóstico", "Open application data": "Abrir dados do aplicativo", "Open logs": "Abrir logs",
    },
    "ru": {
        "Manga Library": "Библиотека манги", "Current Project": "Текущий проект", "Text Translator": "Переводчик текста", "Settings": "Настройки", "Diagnostics": "Диагностика", "＋ New manga project": "＋ Новый проект манги", "LOCAL ONLY\nNo cloud account required": "ТОЛЬКО ЛОКАЛЬНО\nОблачная учётная запись не нужна", "Manga library": "Библиотека манги", "New manga project": "Новый проект манги", "Refresh": "Обновить", "Delete selected": "Удалить выбранное", "Open selected project": "Открыть выбранный проект", "← Library": "← Библиотека", "Project": "Проект", "Open project folder": "Открыть папку проекта", "Rebuild ZIP and PDF": "Пересобрать ZIP и PDF", "Translate complete manga": "Перевести всю мангу", "Cancel": "Отмена", "Ready": "Готово", "Show": "Показать", "All pages": "Все страницы", "Unreviewed": "Не проверены", "Edited": "Изменены", "Approved": "Одобрены", "Needs FIX": "НУЖНО ИСПРАВИТЬ", "Failed": "Ошибки", "Skipped": "Пропущены", "Select visible": "Выбрать видимые", "Skip": "Пропустить", "Include": "Включить", "Remove": "Удалить", "Page preview": "Предпросмотр страницы", "Correction editor": "Редактор исправлений", "Hold original": "Показать оригинал", "← Previous": "← Назад", "Next →": "Далее →", "Delete project": "Удалить проект", "Local text translator": "Локальный переводчик текста", "Translate locally": "Перевести локально", "Local AI settings": "Настройки локального ИИ", "Ollama translation model": "Модель перевода Ollama", "Model": "Модель", "Refresh models": "Обновить модели", "Pull / install model": "Загрузить / установить модель", "Default translation guidance": "Инструкции перевода по умолчанию", "Manga OCR and image processing": "OCR манги и обработка изображений", "Backend folder": "Папка backend", "Browse…": "Обзор…", "Use NVIDIA GPU acceleration": "Использовать ускорение NVIDIA GPU", "Processing": "Обработка", "OCR model": "Модель OCR", "Final output render": "Финальный рендер", "Optional font file": "Необязательный файл шрифта", "Project defaults": "Настройки проекта по умолчанию", "Language code": "Код языка", "Language name": "Название языка", "PDF import DPI": "DPI импорта PDF", "Correction editor controls": "Управление редактором", "Save settings": "Сохранить настройки", "Erase brush": "Кисть стирания", "Select / resize boxes": "Выбор / размер блоков", "Apply erase": "Применить стирание", "Undo": "Отменить", "CHECK PAGE": "ПРОВЕРИТЬ СТРАНИЦУ", "FIX PAGE": "ИСПРАВИТЬ СТРАНИЦУ", "Reset panels": "Сбросить панели", "Text and box settings": "Настройки текста и блока", "Editable text boxes on this page": "Редактируемые текстовые блоки на странице", "Add font…": "Добавить шрифт…", "Add new text box": "Добавить текстовый блок", "Edit selected text": "Изменить выбранный текст", "Apply changes": "Применить изменения", "Save corrected page": "Сохранить исправленную страницу", "Approve without changes": "Одобрить без изменений", "Restore automatic translation": "Восстановить автоматический перевод", "Select language": "Выбрать язык", "Search languages…": "Поиск языков…", "Apply language": "Применить язык", "Also use this as the translation language for the current project": "Также использовать для перевода текущего проекта", "Interface and translation language": "Язык интерфейса и перевода", "Recommended local model": "Рекомендуемая локальная модель", "Run diagnostics": "Запустить диагностику", "Open application data": "Открыть данные приложения", "Open logs": "Открыть журналы",
    },
    "ja": {
        "Manga Library": "マンガライブラリ", "Current Project": "現在のプロジェクト", "Text Translator": "テキスト翻訳", "Settings": "設定", "Diagnostics": "診断", "＋ New manga project": "＋ 新しいマンガプロジェクト", "LOCAL ONLY\nNo cloud account required": "完全ローカル\nクラウドアカウント不要", "Manga library": "マンガライブラリ", "New manga project": "新しいマンガプロジェクト", "Refresh": "更新", "Delete selected": "選択項目を削除", "Open selected project": "選択したプロジェクトを開く", "Select a page": "ページを選択", "← Library": "← ライブラリ", "Project": "プロジェクト", "Open project folder": "プロジェクトフォルダーを開く", "Rebuild ZIP and PDF": "ZIPとPDFを再作成", "Translate complete manga": "マンガ全体を翻訳", "Cancel": "キャンセル", "Ready": "準備完了", "Show": "表示", "All pages": "すべてのページ", "Unreviewed": "未確認", "Edited": "編集済み", "Approved": "承認済み", "Needs FIX": "修正が必要", "Failed": "失敗", "Skipped": "スキップ", "Select visible": "表示中を選択", "Skip": "スキップ", "Include": "含める", "Remove": "削除", "Page preview": "ページプレビュー", "Correction editor": "修正エディター", "Hold original": "原文を表示", "← Previous": "← 前へ", "Next →": "次へ →", "Delete project": "プロジェクトを削除", "Local text translator": "ローカルテキスト翻訳", "Translate locally": "ローカルで翻訳", "Local AI settings": "ローカルAI設定", "Ollama translation model": "Ollama翻訳モデル", "Model": "モデル", "Refresh models": "モデルを更新", "Pull / install model": "モデルを取得 / インストール", "Default translation guidance": "既定の翻訳指示", "Manga OCR and image processing": "マンガOCRと画像処理", "Backend folder": "バックエンドフォルダー", "Browse…": "参照…", "Use NVIDIA GPU acceleration": "NVIDIA GPUアクセラレーションを使用", "Processing": "処理", "OCR model": "OCRモデル", "Final output render": "最終出力レンダー", "Optional font file": "任意のフォントファイル", "Project defaults": "プロジェクト既定値", "Language code": "言語コード", "Language name": "言語名", "PDF import DPI": "PDF読み込みDPI", "Correction editor controls": "修正エディター操作", "Save settings": "設定を保存", "Erase brush": "消去ブラシ", "Select / resize boxes": "ボックス選択 / サイズ変更", "Apply erase": "消去を適用", "Undo": "元に戻す", "CHECK PAGE": "ページを確認", "FIX PAGE": "ページを修正", "Panel layout": "パネル配置", "Reset panels": "パネルをリセット", "Text and box settings": "テキストとボックス設定", "Editable text boxes on this page": "このページの編集可能なテキストボックス", "Page self-check": "ページ自己チェック", "Save and review": "保存と確認", "Translate / rewrite selected box with AI": "選択ボックスをAIで翻訳 / 書き換え", "Add font…": "フォントを追加…", "Auto-fit: shrink only when required": "自動調整：必要な場合のみ縮小", "Add new text box": "新しいテキストボックスを追加", "Edit selected text": "選択テキストを編集", "Apply changes": "変更を適用", "Save corrected page": "修正ページを保存", "Approve without changes": "変更なしで承認", "Restore automatic translation": "自動翻訳を復元", "Select language": "言語を選択", "Search languages…": "言語を検索…", "Apply language": "言語を適用", "Also use this as the translation language for the current project": "現在のプロジェクトの翻訳言語にも使用", "Interface and translation language": "インターフェースと翻訳の言語", "Recommended local model": "推奨ローカルモデル", "Run diagnostics": "診断を実行", "Open application data": "アプリデータを開く", "Open logs": "ログを開く",
    },
    "ko": {
        "Manga Library": "만화 라이브러리", "Current Project": "현재 프로젝트", "Text Translator": "텍스트 번역기", "Settings": "설정", "Diagnostics": "진단", "＋ New manga project": "＋ 새 만화 프로젝트", "LOCAL ONLY\nNo cloud account required": "완전 로컬\n클라우드 계정 불필요", "Manga library": "만화 라이브러리", "New manga project": "새 만화 프로젝트", "Refresh": "새로고침", "Delete selected": "선택 항목 삭제", "Open selected project": "선택한 프로젝트 열기", "Select a page": "페이지 선택", "← Library": "← 라이브러리", "Project": "프로젝트", "Open project folder": "프로젝트 폴더 열기", "Rebuild ZIP and PDF": "ZIP 및 PDF 다시 만들기", "Translate complete manga": "전체 만화 번역", "Cancel": "취소", "Ready": "준비됨", "Show": "표시", "All pages": "모든 페이지", "Unreviewed": "미검토", "Edited": "편집됨", "Approved": "승인됨", "Needs FIX": "수정 필요", "Failed": "실패", "Skipped": "건너뜀", "Select visible": "보이는 항목 선택", "Skip": "건너뛰기", "Include": "포함", "Remove": "제거", "Page preview": "페이지 미리보기", "Correction editor": "교정 편집기", "Hold original": "원본 표시", "← Previous": "← 이전", "Next →": "다음 →", "Delete project": "프로젝트 삭제", "Local text translator": "로컬 텍스트 번역기", "Translate locally": "로컬 번역", "Local AI settings": "로컬 AI 설정", "Ollama translation model": "Ollama 번역 모델", "Model": "모델", "Refresh models": "모델 새로고침", "Pull / install model": "모델 받기 / 설치", "Default translation guidance": "기본 번역 지침", "Manga OCR and image processing": "만화 OCR 및 이미지 처리", "Backend folder": "백엔드 폴더", "Browse…": "찾아보기…", "Use NVIDIA GPU acceleration": "NVIDIA GPU 가속 사용", "Processing": "처리", "OCR model": "OCR 모델", "Final output render": "최종 출력 렌더", "Optional font file": "선택적 글꼴 파일", "Project defaults": "프로젝트 기본값", "Language code": "언어 코드", "Language name": "언어 이름", "PDF import DPI": "PDF 가져오기 DPI", "Correction editor controls": "교정 편집기 제어", "Save settings": "설정 저장", "Erase brush": "지우개 브러시", "Select / resize boxes": "상자 선택 / 크기 조절", "Apply erase": "지우기 적용", "Undo": "실행 취소", "CHECK PAGE": "페이지 검사", "FIX PAGE": "페이지 수정", "Panel layout": "패널 배치", "Reset panels": "패널 초기화", "Text and box settings": "텍스트 및 상자 설정", "Editable text boxes on this page": "이 페이지의 편집 가능한 텍스트 상자", "Page self-check": "페이지 자체 검사", "Save and review": "저장 및 검토", "Translate / rewrite selected box with AI": "선택 상자를 AI로 번역 / 다시 쓰기", "Add font…": "글꼴 추가…", "Auto-fit: shrink only when required": "자동 맞춤: 필요한 경우에만 축소", "Add new text box": "새 텍스트 상자 추가", "Edit selected text": "선택한 텍스트 편집", "Apply changes": "변경 적용", "Save corrected page": "수정된 페이지 저장", "Approve without changes": "변경 없이 승인", "Restore automatic translation": "자동 번역 복원", "Select language": "언어 선택", "Search languages…": "언어 검색…", "Apply language": "언어 적용", "Also use this as the translation language for the current project": "현재 프로젝트의 번역 언어로도 사용", "Interface and translation language": "인터페이스 및 번역 언어", "Recommended local model": "권장 로컬 모델", "Run diagnostics": "진단 실행", "Open application data": "앱 데이터 열기", "Open logs": "로그 열기",
    },
    "zh-CN": {
        "Manga Library": "漫画库", "Current Project": "当前项目", "Text Translator": "文本翻译器", "Settings": "设置", "Diagnostics": "诊断", "＋ New manga project": "＋ 新建漫画项目", "LOCAL ONLY\nNo cloud account required": "完全本地\n无需云账户", "Manga library": "漫画库", "New manga project": "新建漫画项目", "Refresh": "刷新", "Delete selected": "删除所选", "Open selected project": "打开所选项目", "Select a page": "选择页面", "← Library": "← 漫画库", "Project": "项目", "Open project folder": "打开项目文件夹", "Rebuild ZIP and PDF": "重新生成 ZIP 和 PDF", "Translate complete manga": "翻译整部漫画", "Cancel": "取消", "Ready": "就绪", "Show": "显示", "All pages": "全部页面", "Unreviewed": "未审核", "Edited": "已编辑", "Approved": "已批准", "Needs FIX": "需要修复", "Failed": "失败", "Skipped": "已跳过", "Select visible": "选择可见项", "Skip": "跳过", "Include": "包含", "Remove": "移除", "Page preview": "页面预览", "Correction editor": "校正编辑器", "Hold original": "按住查看原图", "← Previous": "← 上一页", "Next →": "下一页 →", "Delete project": "删除项目", "Local text translator": "本地文本翻译器", "Translate locally": "本地翻译", "Local AI settings": "本地 AI 设置", "Ollama translation model": "Ollama 翻译模型", "Model": "模型", "Refresh models": "刷新模型", "Pull / install model": "拉取 / 安装模型", "Default translation guidance": "默认翻译指导", "Manga OCR and image processing": "漫画 OCR 和图像处理", "Backend folder": "后端文件夹", "Browse…": "浏览…", "Use NVIDIA GPU acceleration": "使用 NVIDIA GPU 加速", "Processing": "处理", "OCR model": "OCR 模型", "Final output render": "最终输出渲染", "Optional font file": "可选字体文件", "Project defaults": "项目默认值", "Language code": "语言代码", "Language name": "语言名称", "PDF import DPI": "PDF 导入 DPI", "Correction editor controls": "校正编辑器控制", "Save settings": "保存设置", "Erase brush": "擦除画笔", "Select / resize boxes": "选择 / 调整文本框", "Apply erase": "应用擦除", "Undo": "撤销", "CHECK PAGE": "检查页面", "FIX PAGE": "修复页面", "Panel layout": "面板布局", "Reset panels": "重置面板", "Text and box settings": "文本和文本框设置", "Editable text boxes on this page": "本页可编辑文本框", "Page self-check": "页面自检", "Save and review": "保存并审核", "Translate / rewrite selected box with AI": "使用 AI 翻译 / 改写所选文本框", "Add font…": "添加字体…", "Auto-fit: shrink only when required": "自动适配：仅在需要时缩小", "Add new text box": "添加新文本框", "Edit selected text": "编辑所选文本", "Apply changes": "应用更改", "Save corrected page": "保存校正页面", "Approve without changes": "无更改批准", "Restore automatic translation": "恢复自动翻译", "Select language": "选择语言", "Search languages…": "搜索语言…", "Apply language": "应用语言", "Also use this as the translation language for the current project": "同时用于当前项目的翻译语言", "Interface and translation language": "界面和翻译语言", "Recommended local model": "推荐的本地模型", "Run diagnostics": "运行诊断", "Open application data": "打开应用数据", "Open logs": "打开日志",
    },
}


_SUPPLEMENTS: dict[str, dict[str, str]] = {
    "es": {
        "Language": "Idioma", "Target language": "Idioma de destino", "Context": "Contexto", "Source text": "Texto de origen", "Translation": "Traducción",
        "Create manga project": "Crear proyecto de manga", "Translate a complete manga folder": "Traducir una carpeta completa de manga", "Manga folder": "Carpeta del manga", "Project name": "Nombre del proyecto", "Language code / name": "Código / nombre del idioma", "Manga context": "Contexto del manga", "Extra guidance": "Instrucciones adicionales", "Options": "Opciones", "Translate speech bubbles only": "Traducir solo bocadillos", "Remove detected text without translating": "Eliminar texto detectado sin traducir", "Create and translate": "Crear y traducir",
        "Save": "Guardar", "Discard": "Descartar", "Close": "Cerrar", "Yes": "Sí", "No": "No", "Automatic translation font": "Fuente de traducción automática", "Font for this box": "Fuente de este cuadro", "Rendered size: —": "Tamaño renderizado: —",
    },
    "fr": {
        "Language": "Langue", "Target language": "Langue cible", "Context": "Contexte", "Source text": "Texte source", "Translation": "Traduction",
        "Create manga project": "Créer un projet manga", "Translate a complete manga folder": "Traduire un dossier manga complet", "Manga folder": "Dossier manga", "Project name": "Nom du projet", "Language code / name": "Code / nom de langue", "Manga context": "Contexte du manga", "Extra guidance": "Consignes supplémentaires", "Options": "Options", "Translate speech bubbles only": "Traduire uniquement les bulles", "Remove detected text without translating": "Supprimer le texte détecté sans traduire", "Create and translate": "Créer et traduire",
        "Save": "Enregistrer", "Discard": "Ignorer", "Close": "Fermer", "Yes": "Oui", "No": "Non", "Automatic translation font": "Police de traduction automatique", "Font for this box": "Police de cette zone",
    },
    "de": {
        "Language": "Sprache", "Target language": "Zielsprache", "Context": "Kontext", "Source text": "Quelltext", "Translation": "Übersetzung",
        "Create manga project": "Manga-Projekt erstellen", "Translate a complete manga folder": "Einen vollständigen Manga-Ordner übersetzen", "Manga folder": "Manga-Ordner", "Project name": "Projektname", "Language code / name": "Sprachcode / -name", "Manga context": "Manga-Kontext", "Extra guidance": "Zusätzliche Anweisungen", "Options": "Optionen", "Translate speech bubbles only": "Nur Sprechblasen übersetzen", "Remove detected text without translating": "Erkannten Text ohne Übersetzung entfernen", "Create and translate": "Erstellen und übersetzen",
        "Save": "Speichern", "Discard": "Verwerfen", "Close": "Schließen", "Yes": "Ja", "No": "Nein", "Automatic translation font": "Schrift der automatischen Übersetzung", "Font for this box": "Schrift für dieses Feld",
    },
    "it": {
        "Language": "Lingua", "Target language": "Lingua di destinazione", "Context": "Contesto", "Source text": "Testo sorgente", "Translation": "Traduzione",
        "Create manga project": "Crea progetto manga", "Translate a complete manga folder": "Traduci una cartella manga completa", "Manga folder": "Cartella manga", "Project name": "Nome progetto", "Language code / name": "Codice / nome lingua", "Manga context": "Contesto manga", "Extra guidance": "Istruzioni aggiuntive", "Options": "Opzioni", "Translate speech bubbles only": "Traduci solo i fumetti", "Remove detected text without translating": "Rimuovi il testo rilevato senza tradurre", "Create and translate": "Crea e traduci",
        "Save": "Salva", "Discard": "Scarta", "Close": "Chiudi", "Yes": "Sì", "No": "No", "Automatic translation font": "Font della traduzione automatica", "Font for this box": "Font per questo riquadro",
    },
    "pt-BR": {
        "Language": "Idioma", "Target language": "Idioma de destino", "Context": "Contexto", "Source text": "Texto de origem", "Translation": "Tradução",
        "Create manga project": "Criar projeto de mangá", "Translate a complete manga folder": "Traduzir uma pasta completa de mangá", "Manga folder": "Pasta do mangá", "Project name": "Nome do projeto", "Language code / name": "Código / nome do idioma", "Manga context": "Contexto do mangá", "Extra guidance": "Orientação adicional", "Options": "Opções", "Translate speech bubbles only": "Traduzir apenas balões", "Remove detected text without translating": "Remover texto detectado sem traduzir", "Create and translate": "Criar e traduzir",
        "Save": "Salvar", "Discard": "Descartar", "Close": "Fechar", "Yes": "Sim", "No": "Não", "Automatic translation font": "Fonte da tradução automática", "Font for this box": "Fonte desta caixa",
    },
    "ru": {
        "Language": "Язык", "Target language": "Язык перевода", "Context": "Контекст", "Source text": "Исходный текст", "Translation": "Перевод",
        "Create manga project": "Создать проект манги", "Translate a complete manga folder": "Перевести всю папку манги", "Manga folder": "Папка манги", "Project name": "Название проекта", "Language code / name": "Код / название языка", "Manga context": "Контекст манги", "Extra guidance": "Дополнительные указания", "Options": "Параметры", "Translate speech bubbles only": "Переводить только облачка речи", "Remove detected text without translating": "Удалить распознанный текст без перевода", "Create and translate": "Создать и перевести",
        "Save": "Сохранить", "Discard": "Отбросить", "Close": "Закрыть", "Yes": "Да", "No": "Нет", "Automatic translation font": "Шрифт автоматического перевода", "Font for this box": "Шрифт этого блока",
    },
    "ja": {
        "Language": "言語", "Target language": "翻訳先言語", "Context": "コンテキスト", "Source text": "原文", "Translation": "翻訳",
        "Create manga project": "マンガプロジェクトを作成", "Translate a complete manga folder": "マンガフォルダー全体を翻訳", "Manga folder": "マンガフォルダー", "Project name": "プロジェクト名", "Language code / name": "言語コード / 名前", "Manga context": "マンガのコンテキスト", "Extra guidance": "追加指示", "Options": "オプション", "Translate speech bubbles only": "吹き出しのみ翻訳", "Remove detected text without translating": "翻訳せず検出テキストを削除", "Create and translate": "作成して翻訳",
        "Save": "保存", "Discard": "破棄", "Close": "閉じる", "Yes": "はい", "No": "いいえ", "Automatic translation font": "自動翻訳のフォント", "Font for this box": "このボックスのフォント",
    },
    "ko": {
        "Language": "언어", "Target language": "대상 언어", "Context": "문맥", "Source text": "원문", "Translation": "번역",
        "Create manga project": "만화 프로젝트 만들기", "Translate a complete manga folder": "전체 만화 폴더 번역", "Manga folder": "만화 폴더", "Project name": "프로젝트 이름", "Language code / name": "언어 코드 / 이름", "Manga context": "만화 문맥", "Extra guidance": "추가 지침", "Options": "옵션", "Translate speech bubbles only": "말풍선만 번역", "Remove detected text without translating": "번역하지 않고 감지된 텍스트 제거", "Create and translate": "만들고 번역",
        "Save": "저장", "Discard": "버리기", "Close": "닫기", "Yes": "예", "No": "아니요", "Automatic translation font": "자동 번역 글꼴", "Font for this box": "이 상자의 글꼴",
    },
    "zh-CN": {
        "Language": "语言", "Target language": "目标语言", "Context": "上下文", "Source text": "源文本", "Translation": "翻译",
        "Create manga project": "创建漫画项目", "Translate a complete manga folder": "翻译完整漫画文件夹", "Manga folder": "漫画文件夹", "Project name": "项目名称", "Language code / name": "语言代码 / 名称", "Manga context": "漫画上下文", "Extra guidance": "附加指导", "Options": "选项", "Translate speech bubbles only": "仅翻译对话框", "Remove detected text without translating": "删除检测文本但不翻译", "Create and translate": "创建并翻译",
        "Save": "保存", "Discard": "放弃", "Close": "关闭", "Yes": "是", "No": "否", "Automatic translation font": "自动翻译字体", "Font for this box": "此文本框字体",
    },
}
_RECOMMEND_MODEL_TRANSLATIONS = {
    "es": "Usar modelo recomendado",
    "fr": "Utiliser le modèle recommandé",
    "de": "Empfohlenes Modell verwenden",
    "it": "Usa modello consigliato",
    "pt-BR": "Usar modelo recomendado",
    "ru": "Использовать рекомендуемую модель",
    "ja": "推奨モデルを使用",
    "ko": "권장 모델 사용",
    "zh-CN": "使用推荐模型",
}
for _code, _label in _RECOMMEND_MODEL_TRANSLATIONS.items():
    _SUPPLEMENTS.setdefault(_code, {})["Use recommended model"] = _label

_HARDWARE_AND_ZOOM_TRANSLATIONS = {
    "es": {"Processing hardware": "Hardware de procesamiento", "Automatic — NVIDIA when available, otherwise CPU": "Automático — NVIDIA si está disponible; si no, CPU", "NVIDIA CUDA — maximum GPU performance": "NVIDIA CUDA — máximo rendimiento GPU", "Low VRAM hybrid — limited GPU with system RAM fallback": "Híbrido de poca VRAM — GPU limitada con respaldo en RAM", "CPU only — maximum compatibility": "Solo CPU — máxima compatibilidad", "Retry on CPU if GPU memory is exhausted": "Reintentar en CPU si se agota la memoria GPU", "Low VRAM fallback": "Respaldo de poca VRAM", "Low VRAM resolution cap": "Límite de resolución para poca VRAM", "Zoom out": "Alejar", "Zoom in": "Acercar", "Fit": "Ajustar", "Fit the whole page in the window": "Ajustar toda la página a la ventana", "Wheel: zoom  •  Middle-drag: move": "Rueda: zoom  •  Arrastrar botón central: mover"},
    "fr": {"Processing hardware": "Matériel de traitement", "Automatic — NVIDIA when available, otherwise CPU": "Automatique — NVIDIA si disponible, sinon processeur", "NVIDIA CUDA — maximum GPU performance": "NVIDIA CUDA — performances GPU maximales", "Low VRAM hybrid — limited GPU with system RAM fallback": "Hybride faible VRAM — GPU limité avec repli sur la RAM", "CPU only — maximum compatibility": "Processeur uniquement — compatibilité maximale", "Retry on CPU if GPU memory is exhausted": "Réessayer sur le processeur si la mémoire GPU est épuisée", "Low VRAM fallback": "Repli faible VRAM", "Low VRAM resolution cap": "Limite de résolution faible VRAM", "Zoom out": "Dézoomer", "Zoom in": "Zoomer", "Fit": "Ajuster", "Fit the whole page in the window": "Ajuster la page entière à la fenêtre", "Wheel: zoom  •  Middle-drag: move": "Molette : zoom  •  Glisser bouton central : déplacer"},
    "de": {"Processing hardware": "Verarbeitungshardware", "Automatic — NVIDIA when available, otherwise CPU": "Automatisch — NVIDIA falls verfügbar, sonst CPU", "NVIDIA CUDA — maximum GPU performance": "NVIDIA CUDA — maximale GPU-Leistung", "Low VRAM hybrid — limited GPU with system RAM fallback": "Hybrid für wenig VRAM — begrenzte GPU mit RAM-Ausweichmodus", "CPU only — maximum compatibility": "Nur CPU — maximale Kompatibilität", "Retry on CPU if GPU memory is exhausted": "Bei vollem GPU-Speicher auf CPU wiederholen", "Low VRAM fallback": "Low-VRAM-Ausweichmodus", "Low VRAM resolution cap": "Low-VRAM-Auflösungsgrenze", "Zoom out": "Verkleinern", "Zoom in": "Vergrößern", "Fit": "Einpassen", "Fit the whole page in the window": "Ganze Seite ins Fenster einpassen", "Wheel: zoom  •  Middle-drag: move": "Mausrad: Zoom  •  Mittlere Taste ziehen: Verschieben"},
    "it": {"Processing hardware": "Hardware di elaborazione", "Automatic — NVIDIA when available, otherwise CPU": "Automatico — NVIDIA se disponibile, altrimenti CPU", "NVIDIA CUDA — maximum GPU performance": "NVIDIA CUDA — prestazioni GPU massime", "Low VRAM hybrid — limited GPU with system RAM fallback": "Ibrido VRAM ridotta — GPU limitata con RAM di sistema", "CPU only — maximum compatibility": "Solo CPU — compatibilità massima", "Retry on CPU if GPU memory is exhausted": "Riprova sulla CPU se la memoria GPU è esaurita", "Low VRAM fallback": "Fallback VRAM ridotta", "Low VRAM resolution cap": "Limite risoluzione VRAM ridotta", "Zoom out": "Riduci zoom", "Zoom in": "Aumenta zoom", "Fit": "Adatta", "Fit the whole page in the window": "Adatta l'intera pagina alla finestra", "Wheel: zoom  •  Middle-drag: move": "Rotella: zoom  •  Trascina tasto centrale: sposta"},
    "pt-BR": {"Processing hardware": "Hardware de processamento", "Automatic — NVIDIA when available, otherwise CPU": "Automático — NVIDIA quando disponível; caso contrário CPU", "NVIDIA CUDA — maximum GPU performance": "NVIDIA CUDA — máximo desempenho da GPU", "Low VRAM hybrid — limited GPU with system RAM fallback": "Híbrido de pouca VRAM — GPU limitada com apoio da RAM", "CPU only — maximum compatibility": "Somente CPU — máxima compatibilidade", "Retry on CPU if GPU memory is exhausted": "Tentar novamente na CPU se a memória da GPU acabar", "Low VRAM fallback": "Fallback de pouca VRAM", "Low VRAM resolution cap": "Limite de resolução para pouca VRAM", "Zoom out": "Diminuir zoom", "Zoom in": "Aumentar zoom", "Fit": "Ajustar", "Fit the whole page in the window": "Ajustar a página inteira à janela", "Wheel: zoom  •  Middle-drag: move": "Roda: zoom  •  Arrastar botão do meio: mover"},
    "ru": {"Processing hardware": "Оборудование обработки", "Automatic — NVIDIA when available, otherwise CPU": "Автоматически — NVIDIA при наличии, иначе ЦП", "NVIDIA CUDA — maximum GPU performance": "NVIDIA CUDA — максимальная производительность GPU", "Low VRAM hybrid — limited GPU with system RAM fallback": "Гибрид с малой VRAM — ограниченный GPU и системная ОЗУ", "CPU only — maximum compatibility": "Только ЦП — максимальная совместимость", "Retry on CPU if GPU memory is exhausted": "Повторить на ЦП при нехватке памяти GPU", "Low VRAM fallback": "Резерв для малой VRAM", "Low VRAM resolution cap": "Ограничение разрешения для малой VRAM", "Zoom out": "Уменьшить", "Zoom in": "Увеличить", "Fit": "Вписать", "Fit the whole page in the window": "Вписать всю страницу в окно", "Wheel: zoom  •  Middle-drag: move": "Колесо: масштаб  •  Средняя кнопка: перемещение"},
    "ja": {"Processing hardware": "処理ハードウェア", "Automatic — NVIDIA when available, otherwise CPU": "自動 — NVIDIA が利用可能なら使用、なければ CPU", "NVIDIA CUDA — maximum GPU performance": "NVIDIA CUDA — 最大 GPU 性能", "Low VRAM hybrid — limited GPU with system RAM fallback": "低 VRAM ハイブリッド — GPU を制限しシステム RAM に退避", "CPU only — maximum compatibility": "CPU のみ — 最大互換性", "Retry on CPU if GPU memory is exhausted": "GPU メモリ不足時に CPU で再試行", "Low VRAM fallback": "低 VRAM フォールバック", "Low VRAM resolution cap": "低 VRAM 解像度上限", "Zoom out": "縮小", "Zoom in": "拡大", "Fit": "全体表示", "Fit the whole page in the window": "ページ全体をウィンドウに合わせる", "Wheel: zoom  •  Middle-drag: move": "ホイール：ズーム  •  中ボタンドラッグ：移動"},
    "ko": {"Processing hardware": "처리 하드웨어", "Automatic — NVIDIA when available, otherwise CPU": "자동 — NVIDIA 사용 가능 시 GPU, 아니면 CPU", "NVIDIA CUDA — maximum GPU performance": "NVIDIA CUDA — 최대 GPU 성능", "Low VRAM hybrid — limited GPU with system RAM fallback": "저 VRAM 하이브리드 — 제한된 GPU와 시스템 RAM 대체", "CPU only — maximum compatibility": "CPU 전용 — 최대 호환성", "Retry on CPU if GPU memory is exhausted": "GPU 메모리 부족 시 CPU로 재시도", "Low VRAM fallback": "저 VRAM 대체", "Low VRAM resolution cap": "저 VRAM 해상도 제한", "Zoom out": "축소", "Zoom in": "확대", "Fit": "맞춤", "Fit the whole page in the window": "전체 페이지를 창에 맞춤", "Wheel: zoom  •  Middle-drag: move": "휠: 확대/축소  •  가운데 버튼 드래그: 이동"},
    "zh-CN": {"Processing hardware": "处理硬件", "Automatic — NVIDIA when available, otherwise CPU": "自动 — 有 NVIDIA 时使用，否则使用 CPU", "NVIDIA CUDA — maximum GPU performance": "NVIDIA CUDA — 最高 GPU 性能", "Low VRAM hybrid — limited GPU with system RAM fallback": "低显存混合 — 限制 GPU 并回退到系统内存", "CPU only — maximum compatibility": "仅 CPU — 最高兼容性", "Retry on CPU if GPU memory is exhausted": "GPU 内存不足时使用 CPU 重试", "Low VRAM fallback": "低显存回退", "Low VRAM resolution cap": "低显存分辨率上限", "Zoom out": "缩小", "Zoom in": "放大", "Fit": "适合窗口", "Fit the whole page in the window": "将整页适合窗口", "Wheel: zoom  •  Middle-drag: move": "滚轮：缩放  •  中键拖动：移动"},
}
for _code, _values in _HARDWARE_AND_ZOOM_TRANSLATIONS.items():
    _SUPPLEMENTS.setdefault(_code, {}).update(_values)

_BATCH_TRANSLATION_UI = {
    "es": {"Translation guide": "Guía de traducción", "Retranslate all": "Retraducir todo", "Retranslate selected": "Retraducir selección", "Translate remaining": "Traducir pendientes", "All included pages translated": "Todas las páginas incluidas están traducidas", "Project translation guide": "Guía de traducción del proyecto", "Story and characters": "Historia y personajes", "Names and terminology": "Nombres y terminología", "Dialogue and style guidance": "Guía de diálogo y estilo", "Save guide": "Guardar guía"},
    "fr": {"Translation guide": "Guide de traduction", "Retranslate all": "Retraduire tout", "Retranslate selected": "Retraduire la sélection", "Translate remaining": "Traduire le reste", "All included pages translated": "Toutes les pages incluses sont traduites", "Project translation guide": "Guide de traduction du projet", "Story and characters": "Histoire et personnages", "Names and terminology": "Noms et terminologie", "Dialogue and style guidance": "Consignes de dialogue et de style", "Save guide": "Enregistrer le guide"},
    "de": {"Translation guide": "Übersetzungsleitfaden", "Retranslate all": "Alles neu übersetzen", "Retranslate selected": "Auswahl neu übersetzen", "Translate remaining": "Rest übersetzen", "All included pages translated": "Alle enthaltenen Seiten sind übersetzt", "Project translation guide": "Projekt-Übersetzungsleitfaden", "Story and characters": "Handlung und Figuren", "Names and terminology": "Namen und Begriffe", "Dialogue and style guidance": "Dialog- und Stilvorgaben", "Save guide": "Leitfaden speichern"},
    "it": {"Translation guide": "Guida di traduzione", "Retranslate all": "Ritraduci tutto", "Retranslate selected": "Ritraduci selezione", "Translate remaining": "Traduci rimanenti", "All included pages translated": "Tutte le pagine incluse sono tradotte", "Project translation guide": "Guida di traduzione del progetto", "Story and characters": "Storia e personaggi", "Names and terminology": "Nomi e terminologia", "Dialogue and style guidance": "Indicazioni su dialoghi e stile", "Save guide": "Salva guida"},
    "pt-BR": {"Translation guide": "Guia de tradução", "Retranslate all": "Retraduzir tudo", "Retranslate selected": "Retraduzir seleção", "Translate remaining": "Traduzir restantes", "All included pages translated": "Todas as páginas incluídas foram traduzidas", "Project translation guide": "Guia de tradução do projeto", "Story and characters": "História e personagens", "Names and terminology": "Nomes e terminologia", "Dialogue and style guidance": "Orientação de diálogo e estilo", "Save guide": "Salvar guia"},
    "ru": {"Translation guide": "Руководство по переводу", "Retranslate all": "Перевести всё заново", "Retranslate selected": "Перевести выбранное заново", "Translate remaining": "Перевести оставшееся", "All included pages translated": "Все включённые страницы переведены", "Project translation guide": "Руководство проекта по переводу", "Story and characters": "Сюжет и персонажи", "Names and terminology": "Имена и термины", "Dialogue and style guidance": "Указания по диалогам и стилю", "Save guide": "Сохранить руководство"},
    "ja": {"Translation guide": "翻訳ガイド", "Retranslate all": "すべて再翻訳", "Retranslate selected": "選択ページを再翻訳", "Translate remaining": "未翻訳を翻訳", "All included pages translated": "対象ページはすべて翻訳済み", "Project translation guide": "プロジェクト翻訳ガイド", "Story and characters": "物語と登場人物", "Names and terminology": "固有名詞と用語", "Dialogue and style guidance": "台詞と文体の指示", "Save guide": "ガイドを保存"},
    "ko": {"Translation guide": "번역 가이드", "Retranslate all": "모두 다시 번역", "Retranslate selected": "선택 항목 다시 번역", "Translate remaining": "남은 페이지 번역", "All included pages translated": "포함된 모든 페이지 번역 완료", "Project translation guide": "프로젝트 번역 가이드", "Story and characters": "이야기와 등장인물", "Names and terminology": "이름과 용어", "Dialogue and style guidance": "대사 및 문체 지침", "Save guide": "가이드 저장"},
    "zh-CN": {"Translation guide": "翻译指南", "Retranslate all": "全部重新翻译", "Retranslate selected": "重新翻译所选页面", "Translate remaining": "翻译剩余页面", "All included pages translated": "所有包含页面均已翻译", "Project translation guide": "项目翻译指南", "Story and characters": "故事和角色", "Names and terminology": "名称和术语", "Dialogue and style guidance": "对白和风格指导", "Save guide": "保存指南"},
}
for _code, _values in _BATCH_TRANSLATION_UI.items():
    _SUPPLEMENTS.setdefault(_code, {}).update(_values)

for _code, _values in _SUPPLEMENTS.items():
    TRANSLATIONS.setdefault(_code, {}).update(_values)


LANGUAGE_PROMPTS: dict[str, str] = {
    "en": (
        "Localise the manga into natural, publication-quality English. Read the whole page and recent story context before translating. "
        "Preserve every detected region, but make neighbouring regions flow as one scene. Use idiomatic, character-appropriate English rather than Japanese word order. "
        "Preserve names, relationships, humour, profanity, mature dialogue, sound effects and meaningful honorifics. Correct obvious OCR mistakes from context. "
        "Do not add Japanese, romaji, definitions, explanations, warnings or commentary, and do not invent story details. Output only English."
    ),
    "es": (
        "Localiza el manga a un español natural y de calidad editorial. Lee la página completa y el contexto reciente antes de traducir. "
        "Conserva cada región detectada, pero haz que las regiones vecinas fluyan como una sola escena. Usa un español idiomático y apropiado para cada personaje, no el orden literal del japonés. "
        "Mantén nombres, relaciones, humor, palabrotas, diálogo adulto, efectos de sonido y honoríficos importantes. Corrige errores evidentes de OCR usando el contexto. "
        "No añadas definiciones, explicaciones, advertencias ni comentarios, y no inventes detalles de la historia. Devuelve únicamente español."
    ),
    "fr": (
        "Adapte le manga dans un français naturel, fluide et de qualité éditoriale. Lis toute la page et le contexte récent avant de traduire. "
        "Conserve chaque zone détectée, tout en faisant suivre les zones voisines comme une seule scène. Utilise un français idiomatique adapté à chaque personnage, sans calquer l’ordre japonais. "
        "Préserve les noms, relations, traits d’humour, jurons, dialogues adultes, bruitages et honorifiques utiles. Corrige les erreurs OCR évidentes grâce au contexte. "
        "N’ajoute ni définition, ni explication, ni avertissement, ni commentaire et n’invente aucun élément de l’histoire. Réponds uniquement en français."
    ),
    "de": (
        "Lokalisiere den Manga in natürliches, veröffentlichungsreifes Deutsch. Lies vor der Übersetzung die gesamte Seite und den jüngsten Handlungskontext. "
        "Behalte jede erkannte Region bei, lasse benachbarte Regionen aber wie eine zusammenhängende Szene klingen. Verwende idiomatisches, zur Figur passendes Deutsch statt japanischer Satzstellung. "
        "Erhalte Namen, Beziehungen, Humor, Kraftausdrücke, erwachsene Dialoge, Geräuscheffekte und bedeutungsvolle Honorifics. Korrigiere offensichtliche OCR-Fehler anhand des Kontexts. "
        "Füge keine Definitionen, Erklärungen, Warnungen oder Kommentare hinzu und erfinde keine Handlungselemente. Gib nur Deutsch aus."
    ),
    "it": (
        "Localizza il manga in un italiano naturale e di qualità editoriale. Leggi l’intera pagina e il contesto recente prima di tradurre. "
        "Mantieni ogni area rilevata, ma fai scorrere le aree vicine come un’unica scena. Usa un italiano idiomatico e adatto ai personaggi, non l’ordine letterale del giapponese. "
        "Conserva nomi, relazioni, umorismo, parolacce, dialoghi adulti, effetti sonori e onorifici significativi. Correggi gli errori OCR evidenti usando il contesto. "
        "Non aggiungere definizioni, spiegazioni, avvisi o commenti e non inventare dettagli della storia. Produci soltanto italiano."
    ),
    "pt-BR": (
        "Localize o mangá para um português brasileiro natural e com qualidade editorial. Leia a página inteira e o contexto recente antes de traduzir. "
        "Preserve cada região detectada, mas faça as regiões vizinhas fluírem como uma única cena. Use português idiomático e adequado a cada personagem, sem copiar a ordem literal do japonês. "
        "Mantenha nomes, relações, humor, palavrões, diálogos adultos, efeitos sonoros e honoríficos relevantes. Corrija erros evidentes de OCR com base no contexto. "
        "Não acrescente definições, explicações, avisos ou comentários e não invente detalhes da história. Produza apenas português brasileiro."
    ),
    "ru": (
        "Локализуй мангу на естественный русский язык издательского качества. Перед переводом прочитай всю страницу и недавний контекст сюжета. "
        "Сохраняй каждую распознанную область, но делай соседние области частью одной связной сцены. Используй живой русский язык, соответствующий персонажам, а не японский порядок слов. "
        "Сохраняй имена, отношения, юмор, ругательства, взрослые реплики, звуковые эффекты и значимые обращения. Исправляй очевидные ошибки OCR по контексту. "
        "Не добавляй определения, объяснения, предупреждения или комментарии и не выдумывай детали сюжета. Выводи только русский текст."
    ),
    "ja": (
        "マンガを自然で出版品質の日本語にローカライズしてください。翻訳前にページ全体と直近の物語コンテキストを読んでください。"
        "検出された各領域は維持しつつ、隣接する領域が一つの場面として自然につながるようにしてください。原文の語順を直訳せず、人物の口調に合った自然な日本語を使ってください。"
        "名前、関係性、ユーモア、罵り、成人向けの台詞、効果音、意味のある敬称を保ち、文脈から明らかなOCR誤りを修正してください。"
        "定義、説明、警告、注釈を追加せず、物語の情報を創作しないでください。日本語のみを出力してください。"
    ),
    "ko": (
        "만화를 자연스럽고 출판 가능한 수준의 한국어로 현지화하세요. 번역하기 전에 페이지 전체와 최근 이야기 문맥을 읽으세요. "
        "감지된 각 영역은 유지하되, 인접한 영역이 하나의 장면처럼 자연스럽게 이어지게 하세요. 일본어 어순을 직역하지 말고 인물의 말투에 맞는 자연스러운 한국어를 사용하세요. "
        "이름, 관계, 유머, 욕설, 성인 대사, 효과음과 의미 있는 호칭을 보존하고 문맥으로 명백한 OCR 오류를 수정하세요. "
        "정의, 설명, 경고 또는 해설을 추가하지 말고 이야기 내용을 만들어 내지 마세요. 한국어만 출력하세요."
    ),
    "zh-CN": (
        "请将漫画本地化为自然、达到出版质量的简体中文。翻译前请阅读整页内容和最近的剧情上下文。"
        "保留每个检测区域，但要让相邻区域像同一场景中的连续对白一样自然衔接。不要照搬日语语序，应使用符合角色语气的地道中文。"
        "保留姓名、人物关系、幽默、脏话、成人对白、音效和有意义的敬称，并根据上下文修正明显的OCR错误。"
        "不要添加定义、解释、警告或评论，也不要编造剧情细节。只输出简体中文。"
    ),
}


def profile(code: str | None) -> LanguageProfile:
    return LANGUAGES.get(str(code or "en"), LANGUAGES["en"])


def language_prompt(code: str | None) -> str:
    normalised = str(code or "en")
    return LANGUAGE_PROMPTS.get(normalised, LANGUAGE_PROMPTS["en"])


def translate(text: str, code: str | None) -> str:
    if not text or code in (None, "", "en"):
        return text
    mapping = TRANSLATIONS.get(str(code), {})
    if text in mapping:
        return mapping[text]
    # Preserve keyboard shortcuts and variable suffixes while translating their
    # stable prefix. Example: "Hold original (Alt+O)".
    shortcut_match = re.fullmatch(r"(.+?)\s+(\([^()]+\))", text)
    if shortcut_match and shortcut_match.group(1) in mapping:
        return f"{mapping[shortcut_match.group(1)]} {shortcut_match.group(2)}"
    return text


class I18nManager(QObject):
    language_changed = Signal(str)

    def __init__(self, app: QApplication, language: str = "en") -> None:
        super().__init__(app)
        self.app = app
        self.language = language if language in LANGUAGES else "en"
        self._refreshing = False
        self.timer = QTimer(self)
        self.timer.setInterval(450)
        self.timer.timeout.connect(self.refresh_all)
        self.timer.start()

    def _restore_widget_sources(self, widget: QWidget) -> None:
        if self._skip(widget):
            return
        if widget.isWindow():
            source = widget.property("i18n_window_source")
            if source is not None:
                widget.setWindowTitle(str(source))
                widget.setProperty("i18n_window_rendered", str(source))
        if isinstance(widget, QGroupBox):
            # QGroupBox exposes title()/setTitle(), not text()/setText(). The
            # previous generic text path raised AttributeError during every
            # full-window language refresh, leaving the rest of the UI English.
            source = widget.property("i18n_title_source")
            if source is None:
                source = widget.property("i18n_text_source")  # migrate early V2 state
            if source is not None:
                widget.setTitle(str(source))
                widget.setProperty("i18n_title_source", str(source))
                widget.setProperty("i18n_title_rendered", str(source))
        elif isinstance(widget, (QLabel, QAbstractButton)):
            source = widget.property("i18n_text_source")
            if source is not None:
                widget.setText(str(source))
                widget.setProperty("i18n_text_rendered", str(source))
        source = widget.property("i18n_tooltip_source")
        if source is not None:
            widget.setToolTip(str(source))
            widget.setProperty("i18n_tooltip_rendered", str(source))
        if isinstance(widget, (QLineEdit, QTextEdit)):
            source = widget.property("i18n_placeholder_source")
            if source is not None:
                widget.setPlaceholderText(str(source))
                widget.setProperty("i18n_placeholder_rendered", str(source))
        if isinstance(widget, QComboBox) and not widget.isEditable():
            sources = widget.property("i18n_combo_sources")
            if sources is not None:
                for index, source in enumerate(sources[: widget.count()]):
                    widget.setItemText(index, str(source))
        if isinstance(widget, QTabWidget):
            sources = widget.property("i18n_tab_sources")
            if sources is not None:
                for index, source in enumerate(sources[: widget.count()]):
                    widget.setTabText(index, str(source))

    def _restore_all_sources(self) -> None:
        for root in self.app.topLevelWidgets():
            self._restore_widget_sources(root)
            for child in root.findChildren(QWidget):
                self._restore_widget_sources(child)

    def set_language(self, code: str) -> None:
        code = code if code in LANGUAGES else "en"
        # Capture any labels changed by application code while the old language
        # was active, then restore the stable English source strings before
        # applying the next pack. This prevents translated text from becoming the
        # source text and guarantees that switching back to English fully resets
        # every label, tab and combo-box item.
        self.refresh_all(force=False)
        self._restore_all_sources()
        changed = code != self.language
        self.language = code
        self.refresh_all(force=True)
        if changed:
            self.language_changed.emit(code)

    def refresh_all(self, force: bool = False) -> None:
        if self._refreshing:
            return
        self._refreshing = True
        try:
            for widget in self.app.topLevelWidgets():
                self._translate_tree(widget, force=force)
        finally:
            self._refreshing = False

    def _translate_tree(self, root: QWidget, *, force: bool = False) -> None:
        self._translate_widget(root, force=force)
        for child in root.findChildren(QWidget):
            self._translate_widget(child, force=force)

    @staticmethod
    def _skip(widget: QWidget) -> bool:
        return bool(widget.property("i18n_skip"))

    def _translated_property(self, widget: QWidget, key: str, current: str, setter, *, force: bool = False) -> None:
        if not current and not widget.property(key + "_source"):
            return
        source_key = key + "_source"
        rendered_key = key + "_rendered"
        source = widget.property(source_key)
        rendered = widget.property(rendered_key)
        if source is None:
            source = current
        elif current != rendered and current != translate(str(source), self.language):
            # Application code changed the label/status after the previous pass.
            source = current
        result = translate(str(source), self.language)
        if force or current != result:
            setter(result)
        widget.setProperty(source_key, source)
        widget.setProperty(rendered_key, result)

    def _translate_widget(self, widget: QWidget, *, force: bool = False) -> None:
        if self._skip(widget):
            return
        if widget.isWindow():
            self._translated_property(widget, "i18n_window", widget.windowTitle(), widget.setWindowTitle, force=force)
        if isinstance(widget, QGroupBox):
            self._translated_property(widget, "i18n_title", widget.title(), widget.setTitle, force=force)
        elif isinstance(widget, (QLabel, QAbstractButton)):
            self._translated_property(widget, "i18n_text", widget.text(), widget.setText, force=force)
        tooltip = widget.toolTip()
        if tooltip:
            self._translated_property(widget, "i18n_tooltip", tooltip, widget.setToolTip, force=force)
        if isinstance(widget, QLineEdit):
            placeholder = widget.placeholderText()
            if placeholder:
                self._translated_property(widget, "i18n_placeholder", placeholder, widget.setPlaceholderText, force=force)
        elif isinstance(widget, QTextEdit):
            placeholder = widget.placeholderText()
            if placeholder:
                self._translated_property(widget, "i18n_placeholder", placeholder, widget.setPlaceholderText, force=force)
        if isinstance(widget, QComboBox) and not widget.isEditable():
            sources = widget.property("i18n_combo_sources")
            if sources is None or len(sources) != widget.count():
                sources = [widget.itemText(index) for index in range(widget.count())]
                widget.setProperty("i18n_combo_sources", sources)
            for index, source in enumerate(sources):
                result = translate(str(source), self.language)
                if widget.itemText(index) != result:
                    widget.setItemText(index, result)
        if isinstance(widget, QTabWidget):
            sources = widget.property("i18n_tab_sources")
            if sources is None or len(sources) != widget.count():
                sources = [widget.tabText(index) for index in range(widget.count())]
                widget.setProperty("i18n_tab_sources", sources)
            for index, source in enumerate(sources):
                result = translate(str(source), self.language)
                if widget.tabText(index) != result:
                    widget.setTabText(index, result)


_MANAGER: I18nManager | None = None


def install(app: QApplication, language: str = "en") -> I18nManager:
    global _MANAGER
    _MANAGER = I18nManager(app, language)
    return _MANAGER


def manager() -> I18nManager | None:
    return _MANAGER


def set_language(code: str) -> None:
    if _MANAGER is not None:
        _MANAGER.set_language(code)


def current_language() -> str:
    return _MANAGER.language if _MANAGER is not None else "en"
