from __future__ import annotations

import asyncio
import traceback
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import QObject, QRunnable, Signal, Slot

from .ollama import list_models, translate_text
from .project_service import create_project_from_source, rebuild_exports, translate_project
from .translator import TranslationProcess


class WorkerSignals(QObject):
    progress = Signal(int, str)
    result = Signal(object)
    error = Signal(str, str)
    finished = Signal()


class FunctionWorker(QRunnable):
    def __init__(self, function: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        super().__init__()
        self.function = function
        self.args = args
        self.kwargs = kwargs
        self.signals = WorkerSignals()

    @Slot()
    def run(self) -> None:
        try:
            result = self.function(*self.args, **self.kwargs)
            self.signals.result.emit(result)
        except Exception as exc:
            self.signals.error.emit(str(exc), traceback.format_exc())
        finally:
            self.signals.finished.emit()


class ProjectTranslationWorker(QRunnable):
    def __init__(
        self,
        project: Any,
        settings: dict[str, Any],
        *,
        page_indexes: list[int] | None = None,
        force_retranslate: bool = False,
        scope_name: str = "included",
        rebuild_after: bool = True,
    ) -> None:
        super().__init__()
        self.project = project
        self.settings = settings
        self.signals = WorkerSignals()
        self.process = TranslationProcess()
        self.page_indexes = list(page_indexes) if page_indexes is not None else None
        self.force_retranslate = bool(force_retranslate)
        self.scope_name = str(scope_name or "included")
        self.rebuild_after = bool(rebuild_after)

    def cancel(self) -> None:
        self.process.cancel()

    @Slot()
    def run(self) -> None:
        try:
            result = translate_project(
                self.project,
                self.settings,
                self.process,
                on_progress=lambda value, message: self.signals.progress.emit(value, message),
                page_indexes=self.page_indexes,
                force_retranslate=self.force_retranslate,
                scope_name=self.scope_name,
                rebuild_after=self.rebuild_after,
            )
            self.signals.result.emit(result)
        except Exception as exc:
            self.project.status = "cancelled" if self.process.cancelled else "failed"
            self.project.error = str(exc)
            self.project.message = str(exc)
            self.project.save()
            self.signals.error.emit(str(exc), traceback.format_exc())
        finally:
            self.signals.finished.emit()


def make_project_worker(source: Path, values: dict[str, Any], settings: dict[str, Any]) -> FunctionWorker:
    worker: FunctionWorker

    def operation() -> Any:
        return create_project_from_source(
            source,
            name=values["name"],
            target_language_code=values["target_language_code"],
            target_language_name=values["target_language_name"],
            context=values.get("context", ""),
            glossary=values.get("glossary", ""),
            prompt=values.get("prompt", ""),
            bubbles_only=values.get("bubbles_only", False),
            clean_only=values.get("clean_only", False),
            pdf_dpi=int(settings.get("pdf_dpi", 180)),
            on_progress=lambda value, message: worker.signals.progress.emit(value, message),
        )

    worker = FunctionWorker(operation)
    return worker


def make_export_worker(project: Any) -> FunctionWorker:
    return FunctionWorker(rebuild_exports, project)


def make_models_worker(base_url: str) -> FunctionWorker:
    return FunctionWorker(lambda: asyncio.run(list_models(base_url)))


def make_text_translation_worker(base_url: str, model: str, text: str, target: str, context: str, prompt: str, hardware_mode: str = "auto") -> FunctionWorker:
    return FunctionWorker(lambda: asyncio.run(translate_text(base_url, model, text, target, context, prompt, hardware_mode)))
