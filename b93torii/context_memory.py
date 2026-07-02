from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .translation_quality import quality_issues

_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")
_WS_RE = re.compile(r"\s+")


@dataclass(slots=True)
class TranslationPair:
    source: str = ""
    translation: str = ""


@dataclass(slots=True)
class PageMemory:
    page: int
    lines: list[str] = field(default_factory=list)
    pairs: list[TranslationPair] = field(default_factory=list)


@dataclass(slots=True)
class StoryMemory:
    """A page-indexed continuity memory for long manga projects.

    Older releases only retained the last few pages *processed*.  That meant a
    selected-page retranslation could accidentally feed later-story dialogue to an
    earlier page, and long chapters quickly lost names and relationships.  Memory is
    now kept by physical page number and a page only receives continuity from pages
    that precede it in the book.
    """

    version: int = 2
    glossary: dict[str, str] = field(default_factory=dict)
    recent_pages: list[PageMemory] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path) -> "StoryMemory":
        try:
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError, TypeError):
            return cls()
        recent: list[PageMemory] = []
        for item in raw.get("recent_pages", []):
            if not isinstance(item, dict):
                continue
            try:
                page = int(item.get("page", 0))
            except (TypeError, ValueError):
                continue
            lines = [str(value).strip() for value in item.get("lines", []) if str(value).strip()]
            pairs: list[TranslationPair] = []
            for raw_pair in item.get("pairs", []):
                if not isinstance(raw_pair, dict):
                    continue
                source = str(raw_pair.get("source", "")).strip()
                translation = str(raw_pair.get("translation", "")).strip()
                if translation:
                    pairs.append(TranslationPair(source=source, translation=translation))
            if page > 0 and (lines or pairs):
                recent.append(PageMemory(page=page, lines=lines, pairs=pairs))
        glossary = raw.get("glossary", {})
        if not isinstance(glossary, dict):
            glossary = {}
        by_page: dict[int, PageMemory] = {item.page: item for item in recent}
        return cls(
            version=max(2, int(raw.get("version", 1) or 1)),
            glossary={str(key): str(value) for key, value in glossary.items() if str(key).strip() and str(value).strip()},
            recent_pages=[by_page[key] for key in sorted(by_page)][-96:],
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        ordered = sorted(self.recent_pages, key=lambda item: item.page)[-96:]
        payload = {
            "version": 2,
            "glossary": self.glossary,
            "recent_pages": [
                {
                    "page": item.page,
                    "lines": item.lines,
                    "pairs": [
                        {"source": pair.source, "translation": pair.translation}
                        for pair in item.pairs
                    ],
                }
                for item in ordered
            ],
        }
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)

    @staticmethod
    def _append_with_budget(sections: list[str], section: str, max_chars: int) -> bool:
        candidate = "\n\n".join([*sections, section]) if sections else section
        if len(candidate) <= max_chars:
            sections.append(section)
            return True
        return False

    def build_context(
        self,
        project_context: str,
        *,
        current_page: int | None = None,
        max_chars: int = 7600,
        previous_page_limit: int = 10,
    ) -> str:
        """Build continuity using only pages that occur before ``current_page``.

        The most recent preceding pages are included first and are never truncated in
        the middle of a sentence.  Source/translation pairs are retained where space
        allows so the model can preserve established names, pronouns and recurring
        terminology instead of seeing an English-only transcript.
        """

        max_chars = max(800, int(max_chars))
        sections: list[str] = []
        if project_context.strip():
            self._append_with_budget(
                sections,
                "PROJECT STORY, CHARACTER AND STYLE NOTES:\n" + project_context.strip(),
                max_chars,
            )
        if self.glossary:
            glossary_lines = [f"- {source} => {target}" for source, target in sorted(self.glossary.items())]
            self._append_with_budget(
                sections,
                "ESTABLISHED NAMES AND TERMS — preserve these exactly:\n" + "\n".join(glossary_lines),
                max_chars,
            )

        ordered = sorted(self.recent_pages, key=lambda item: item.page)
        if current_page is not None:
            ordered = [item for item in ordered if item.page < int(current_page)]
        ordered = ordered[-max(1, int(previous_page_limit)):]

        continuity_sections: list[str] = []
        # Build newest-to-oldest for budget priority, then restore chronological order.
        for page in reversed(ordered):
            rows: list[str] = []
            if page.pairs:
                for pair in page.pairs[-14:]:
                    translation = _WS_RE.sub(" ", pair.translation).strip()
                    source = _WS_RE.sub(" ", pair.source).strip()
                    if not translation:
                        continue
                    if source:
                        rows.append(f"- {source} -> {translation}")
                    else:
                        rows.append(f"- {translation}")
            else:
                rows.extend(f"- {_WS_RE.sub(' ', line).strip()}" for line in page.lines[-16:] if line.strip())
            if not rows:
                continue
            section = f"Page {page.page}:\n" + "\n".join(rows)
            prefix = "PREVIOUS-PAGE CONTINUITY — facts and established wording only; never copy blindly:\n"
            existing = list(reversed(continuity_sections))
            candidate_body = "\n\n".join([*existing, section])
            candidate = "\n\n".join([*sections, prefix + candidate_body]) if sections else prefix + candidate_body
            if len(candidate) <= max_chars:
                continuity_sections.append(section)
            else:
                break
        if continuity_sections:
            sections.append(
                "PREVIOUS-PAGE CONTINUITY — facts and established wording only; never copy blindly:\n"
                + "\n\n".join(reversed(continuity_sections))
            )
        return "\n\n".join(sections)

    def record_page(self, page: int, report_path: Path, metadata_path: Path) -> None:
        lines: list[str] = []
        pairs: list[TranslationPair] = []
        payloads: list[dict[str, Any]] = []
        for path in (report_path, metadata_path):
            try:
                payload = json.loads(path.read_text(encoding="utf-8-sig"))
            except (OSError, json.JSONDecodeError, TypeError):
                continue
            if isinstance(payload, dict):
                payloads.append(payload)

        for payload in payloads:
            groups = payload.get("groups")
            if not isinstance(groups, list):
                groups = payload.get("regions")
            if not isinstance(groups, list):
                continue
            for item in groups:
                if not isinstance(item, dict):
                    continue
                value = str(item.get("translation", "")).strip()
                source = str(item.get("source", item.get("text", ""))).strip()
                if not value or quality_issues(value, source, 96, allow_cjk=False) or _CJK_RE.search(value):
                    continue
                lines.append(value)
                pairs.append(TranslationPair(source=source, translation=value))
            if lines:
                break

        deduplicated_lines: list[str] = []
        deduplicated_pairs: list[TranslationPair] = []
        seen: set[str] = set()
        for pair in pairs:
            compact = _WS_RE.sub(" ", pair.translation).strip()
            source = _WS_RE.sub(" ", pair.source).strip()
            key = re.sub(r"[^a-z0-9]+", "", compact.casefold())
            if not compact or key in seen:
                continue
            seen.add(key)
            deduplicated_lines.append(compact)
            deduplicated_pairs.append(TranslationPair(source=source, translation=compact))
        if not deduplicated_lines:
            for line in lines:
                compact = _WS_RE.sub(" ", line).strip()
                key = re.sub(r"[^a-z0-9]+", "", compact.casefold())
                if not compact or key in seen:
                    continue
                seen.add(key)
                deduplicated_lines.append(compact)

        if deduplicated_lines:
            self.recent_pages = [item for item in self.recent_pages if item.page != int(page)]
            self.recent_pages.append(
                PageMemory(
                    page=int(page),
                    lines=deduplicated_lines[-24:],
                    pairs=deduplicated_pairs[-24:],
                )
            )
            self.recent_pages = sorted(self.recent_pages, key=lambda item: item.page)[-96:]


def memory_path(project_folder: Path) -> Path:
    return project_folder / "story-memory.json"
