from __future__ import annotations

import io
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import httpx
from PIL import Image

from .boundary_detection import detect_boundary
from .box_geometry import box_shape, normalise_automatic_ownership, overlap_ratio_smaller, owned_page_mask, subtract_neighbour_shapes
from .context_memory import StoryMemory, memory_path
from .imaging import render_text_boxes_with_metrics, restore_mask_from_clean, restore_regions_from_clean
from .layout_repair import (
    _translation_quality_issues,
    discover_comic_font,
    load_metadata,
    ordered_regions,
    repair_boxed_layout,
)
from .models import PageRecord, ProjectManifest, TextBox
from .project_service import save_page_edit

_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_REPEAT_WORD_RE = re.compile(r"\b([A-Za-z][A-Za-z'’-]{1,})\s+\1\b", re.I)
_SPACE_PUNCT_RE = re.compile(r"\s+[,.!?;:]")
_PROMPT_LEAK_RE = re.compile(
    r"\b(?:japanese ocr in reading order|story continuity reference|rough machine draft to improve|"
    r"full page context|quality correction|user-supplied story notes|recent english continuity|"
    r"established names and terms|additional user guidance|continuity reference only|"
    r"source region\s*<\|?\d+\|?>)\b",
    re.I,
)


@dataclass(slots=True)
class PageAudit:
    status: str
    score: int
    issues: list[str] = field(default_factory=list)
    box_count: int = 0
    untranslated_count: int = 0
    overflow_count: int = 0
    small_text_count: int = 0
    overlap_count: int = 0
    checked_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass(slots=True)
class PageFixResult:
    page_index: int
    box_count: int
    audit: PageAudit
    warnings: list[str] = field(default_factory=list)


@dataclass(slots=True)
class AuditIssueDetail:
    title: str
    finding: str
    suggestion: str
    location: str = ""
    source_text: str = ""
    current_text: str = ""
    related_indexes: list[int] = field(default_factory=list)
    rectangle: tuple[int, int, int, int] | None = None


def page_work_dir(project: ProjectManifest, page: PageRecord) -> Path:
    return project.folder / "translation-work" / f"page-{page.index:05d}"


def page_metadata_path(project: ProjectManifest, page: PageRecord) -> Path:
    return page_work_dir(project, page) / "regions.json"


def page_inpainted_path(project: ProjectManifest, page: PageRecord) -> Path:
    return page_work_dir(project, page) / "inpainted.png"


def page_report_path(project: ProjectManifest, page: PageRecord) -> Path:
    return page_work_dir(project, page) / "localisation-report.json"


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, json.JSONDecodeError, TypeError):
        return {}


def _rect(raw: Sequence[Any] | Any) -> tuple[int, int, int, int] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        x1, y1, x2, y2 = [int(round(float(value))) for value in raw]
    except (TypeError, ValueError):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _intersection_over_smaller(a: Sequence[int], b: Sequence[int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    smaller = min(max(1, (ax2 - ax1) * (ay2 - ay1)), max(1, (bx2 - bx1) * (by2 - by1)))
    return intersection / smaller


def _basic_language_issues(text: str) -> list[str]:
    issues: list[str] = []
    value = re.sub(r"\s+", " ", text).strip()
    if not value:
        return ["empty lettering"]
    if _CJK_RE.search(value):
        issues.append("contains untranslated Japanese/CJK text")
    if _PROMPT_LEAK_RE.search(value):
        issues.append("contains leaked OCR/context prompt instructions")
    if _REPEAT_WORD_RE.search(value):
        issues.append("contains a repeated word")
    if _SPACE_PUNCT_RE.search(value):
        issues.append("has incorrect spacing before punctuation")
    if value.count('"') % 2:
        issues.append("has an unmatched quotation mark")
    if value.count("(") != value.count(")"):
        issues.append("has unmatched parentheses")
    return issues




def _ollama_grammar_review(
    items: list[tuple[int, str, str]],
    settings: dict[str, Any],
    context: str,
) -> list[str]:
    if not items:
        return []
    numbered = []
    for index, source, translation in items:
        numbered.append(
            f"BOX {index}\nSOURCE OCR: {source or '[not available]'}\nENGLISH LETTERING: {translation}"
        )
    system = (
        "You are a senior English manga copy editor. Check the supplied English lettering for grammar, natural dialogue, "
        "awkward literal phrasing, missing words, repeated words, punctuation, and whether it reads like human localisation. "
        "Do not object to profanity or mature dialogue. Do not invent story facts. Return strict JSON only in this form: "
        '{"issues":[{"index":1,"issue":"brief reason","corrected":"better lettering"}]}. '
        "Return an empty issues array when every box is publication-ready. /no_think"
    )
    user = "\n\n".join(numbered)
    if context.strip():
        user += "\n\nSTORY CONTEXT (reference only):\n" + context.strip()[-5000:]
    review_options: dict[str, Any] = {"temperature": 0.05, "top_p": 0.9, "num_ctx": 8192}
    hardware_mode = str(settings.get("hardware_mode", "auto") or "auto").casefold()
    if hardware_mode == "cpu":
        review_options["num_gpu"] = 0
    elif hardware_mode == "low_vram":
        review_options["num_gpu"] = 1
        review_options["num_ctx"] = 4096
    response = httpx.post(
        str(settings.get("ollama_url", "http://127.0.0.1:11434")).rstrip("/") + "/api/chat",
        json={
            "model": str(settings.get("localisation_model") or settings.get("ollama_model", "qwen3:8b")),
            "stream": False,
            "think": False,
            "format": "json",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "options": review_options,
            "keep_alive": "10m",
        },
        timeout=float(settings.get("page_review_timeout", 180)),
    )
    response.raise_for_status()
    content = str(response.json().get("message", {}).get("content", "")).strip()
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.I | re.S).strip()
    payload = json.loads(content)
    raw_issues = payload.get("issues", []) if isinstance(payload, dict) else []
    results: list[str] = []
    for item in raw_issues if isinstance(raw_issues, list) else []:
        if not isinstance(item, dict):
            continue
        try:
            index = int(item.get("index", 0))
        except (TypeError, ValueError):
            continue
        issue = re.sub(r"\s+", " ", str(item.get("issue", "")).strip())
        corrected = re.sub(r"\s+", " ", str(item.get("corrected", "")).strip())
        if not issue:
            continue
        message = f"Box {index}: AI grammar/style review — {issue}."
        if corrected:
            message += f" Suggested wording: {corrected}"
        results.append(message)
    return results


def _load_report_groups(project: ProjectManifest, page: PageRecord) -> list[dict[str, Any]]:
    payload = _read_json(page_report_path(project, page))
    groups = payload.get("groups", [])
    return [item for item in groups if isinstance(item, dict)] if isinstance(groups, list) else []


def _issue_suggestion(message: str) -> str:
    value = message.casefold()
    suggested_match = re.search(r"suggested wording:\s*(.+)$", message, re.I)
    if suggested_match:
        return f"Replace the current lettering with: {suggested_match.group(1).strip()}"
    if "too long" in value or "word space" in value:
        return "Rewrite the English more concisely, enlarge the boundary, or enable Auto-fit. Use ‘Translate / rewrite selected box with AI’ for a shorter natural line."
    if "dictionary-style explanation" in value:
        return "Replace the explanation with only the dialogue or narration the reader should see. Do not include definitions, notes or translation commentary."
    if "untranslated japanese" in value or "untranslated cjk" in value:
        return "Retranslate this region after checking the OCR source. If the lettering is stylised or decorative, correct the OCR or type the intended English manually."
    if "no translation was returned" in value or "empty lettering" in value:
        return "Retranslate this region or type the missing English manually, then run CHECK PAGE again."
    if "repeated word" in value:
        return "Remove the duplicated word and reread the full sentence for natural flow."
    if "incorrect spacing before punctuation" in value:
        return "Remove the space before the punctuation mark."
    if "unmatched quotation" in value:
        return "Add or remove the unmatched quotation mark so the dialogue punctuation is balanced."
    if "unmatched parentheses" in value:
        return "Add or remove the unmatched parenthesis so the lettering is balanced."
    if "prompt" in value and "leak" in value:
        return "Do not keep this text. Retranslate the affected region or page so only reader-facing lettering remains."
    if "grammar/style review" in value or "literal" in value or "awkward" in value or "too formal" in value:
        return "Rewrite the line as natural English dialogue while preserving the intended meaning, character voice and surrounding story context."
    if "exceeds its boundary" in value or "overflow" in value or "not fully contained" in value:
        return "Shorten the wording, enlarge the boundary, reduce the preferred font size, or enable Auto-fit until all lettering stays inside the highlighted region."
    if "too small" in value or "only" in value and "px" in value:
        return "Shorten the wording or enlarge the boundary so the fitted font can remain above the project’s minimum readable size."
    if "overlap" in value:
        return "Move or resize the highlighted boundaries until they no longer overlap. Keep each caption inside its own bubble or panel."
    if "outside the page" in value:
        return "Move or redraw the boundary so every edge remains inside the page."
    if "invalid boundary" in value or "too small to edit safely" in value:
        return "Redraw or enlarge the boundary around the correct bubble, caption or sign."
    if "metadata is missing" in value or "metadata could not be read" in value:
        return "Retranslate this page to regenerate its OCR-region metadata before using automatic FIX or detailed region editing."
    if "automatic translation image" in value:
        return "Retranslate the page so a valid automatic translation image is created."
    if "prepared page is missing" in value or "final page image could not be read" in value:
        return "Restore or re-import the source page, then retranslate it."
    if "ai grammar/style review could not run" in value:
        return "Check that Ollama is running and the selected model is installed, then run CHECK PAGE again. The other non-AI checks are still valid."
    return "Review the highlighted region, correct the wording or boundary as needed, then run CHECK PAGE again."


def _union_rectangles(rectangles: Iterable[Sequence[int]]) -> tuple[int, int, int, int] | None:
    valid = [rect for rect in (_rect(item) for item in rectangles) if rect]
    if not valid:
        return None
    return (
        min(item[0] for item in valid),
        min(item[1] for item in valid),
        max(item[2] for item in valid),
        max(item[3] for item in valid),
    )


def describe_audit_issue(
    project: ProjectManifest,
    page: PageRecord,
    issue: str,
) -> AuditIssueDetail:
    """Turn a compact saved audit message into clickable editor guidance.

    Audit results remain stored as strings for backwards compatibility. This helper
    enriches them at display time with the current OCR/source text, exact geometry
    and a concrete editing suggestion.
    """

    message = re.sub(r"\s+", " ", str(issue or "")).strip()
    title = message or "Page check finding"
    finding = message or "The page checker reported an unspecified issue."
    suggestion = _issue_suggestion(message)
    location = "Page-wide check"
    source_text = ""
    current_text = ""
    related_indexes: list[int] = []
    rectangle: tuple[int, int, int, int] | None = None

    single = re.match(r"^(Box|Detected box|OCR region)\s+(\d+):\s*(.+)$", message, re.I)
    multiple = re.match(r"^(Boxes|Detected boxes)\s+(\d+)\s+and\s+(\d+):\s*(.+)$", message, re.I)

    if single:
        kind = single.group(1).casefold()
        index = max(1, int(single.group(2)))
        body = single.group(3).strip()
        related_indexes = [index]
        title = f"{single.group(1).title()} {index} — {body.rstrip('.')}"
        finding = body

        if kind == "box" and index <= len(page.text_boxes):
            box = page.text_boxes[index - 1]
            rectangle = (box.x, box.y, box.x + box.width, box.y + box.height)
            location = (
                f"Editable box {index}: x={box.x}, y={box.y}, "
                f"size={box.width}×{box.height}px, requested font={box.font_size}px"
            )
            if box.rotation:
                location += f", rotation={box.rotation:.1f}°"
            source_text = box.source_text.strip()
            current_text = box.text.strip()
        elif kind == "detected box":
            groups = _load_report_groups(project, page)
            if index <= len(groups):
                group = groups[index - 1]
                rectangle = _rect(group.get("bbox", []))
                if rectangle:
                    x1, y1, x2, y2 = rectangle
                    location = f"Detected box {index}: x={x1}, y={y1}, size={x2 - x1}×{y2 - y1}px"
                source_text = str(group.get("source", "")).strip()
                current_text = str(group.get("translation", "")).strip()
                font_size = int(group.get("font_size", 0) or 0)
                if font_size:
                    location += f", rendered font={font_size}px"
        elif kind == "ocr region":
            try:
                regions = load_metadata(page_metadata_path(project, page))
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                regions = []
            if index <= len(regions):
                region = regions[index - 1]
                rectangle = region.xyxy
                x1, y1, x2, y2 = rectangle
                location = (
                    f"OCR region {index}: x={x1}, y={y1}, size={x2 - x1}×{y2 - y1}px, "
                    f"OCR font estimate={region.font_size}px"
                )
                source_text = region.source.strip()
                current_text = region.translation.strip()

    elif multiple:
        first = max(1, int(multiple.group(2)))
        second = max(1, int(multiple.group(3)))
        body = multiple.group(4).strip()
        related_indexes = [first, second]
        title = f"{multiple.group(1).title()} {first} and {second} — {body.rstrip('.')}"
        finding = body
        if multiple.group(1).casefold() == "boxes":
            selected = [page.text_boxes[i - 1] for i in related_indexes if i <= len(page.text_boxes)]
            rectangle = _union_rectangles(
                (box.x, box.y, box.x + box.width, box.y + box.height) for box in selected
            )
            if selected:
                location = "Editable boxes " + " and ".join(str(item) for item in related_indexes)
                current_text = " | ".join(box.text.strip() for box in selected if box.text.strip())
                source_text = " | ".join(box.source_text.strip() for box in selected if box.source_text.strip())
        else:
            groups = _load_report_groups(project, page)
            selected_groups = [groups[i - 1] for i in related_indexes if i <= len(groups)]
            rectangle = _union_rectangles(group.get("bbox", []) for group in selected_groups)
            if selected_groups:
                location = "Detected boxes " + " and ".join(str(item) for item in related_indexes)
                current_text = " | ".join(str(group.get("translation", "")).strip() for group in selected_groups if str(group.get("translation", "")).strip())
                source_text = " | ".join(str(group.get("source", "")).strip() for group in selected_groups if str(group.get("source", "")).strip())

    long_match = re.search(r"too long \((\d+) words for a (\d+)-word space\)", message, re.I)
    if long_match:
        finding = (
            f"The current English contains {long_match.group(1)} words, but this region is estimated to fit about "
            f"{long_match.group(2)} words at a readable size."
        )

    return AuditIssueDetail(
        title=title,
        finding=finding.rstrip("."),
        suggestion=suggestion,
        location=location,
        source_text=source_text,
        current_text=current_text,
        related_indexes=related_indexes,
        rectangle=rectangle,
    )


def source_text_for_rectangle(
    project: ProjectManifest,
    page: PageRecord,
    rectangle: Sequence[int],
) -> str:
    selected = _rect(rectangle)
    metadata = page_metadata_path(project, page)
    if not selected or not metadata.exists():
        return ""
    matches = []
    try:
        regions = load_metadata(metadata)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return ""
    for region in regions:
        if _intersection_over_smaller(selected, region.xyxy) >= 0.18:
            matches.append(region)
            continue
        cx, cy = region.center
        if selected[0] <= cx <= selected[2] and selected[1] <= cy <= selected[3]:
            matches.append(region)
    return "".join(region.source for region in ordered_regions(matches)).strip()


def clean_editor_rectangle(
    project: ProjectManifest,
    page: PageRecord,
    image_bytes: bytes,
    rectangle: Sequence[int],
    boundary_points: Sequence[Sequence[int]] | None = None,
) -> bytes:
    clean = page_inpainted_path(project, page)
    selected = _rect(rectangle)
    if not selected or not clean.exists():
        return image_bytes
    shape: Sequence[Any] = selected
    if boundary_points:
        valid_points: list[list[int]] = []
        for point in boundary_points:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                continue
            try:
                valid_points.append([int(round(float(point[0]))), int(round(float(point[1])))])
            except (TypeError, ValueError):
                continue
        if len(valid_points) >= 3:
            shape = valid_points
    return restore_regions_from_clean(image_bytes, clean.read_bytes(), [shape], feather=2)



def clean_editor_box(
    project: ProjectManifest,
    page: PageRecord,
    image_bytes: bytes,
    box: TextBox,
    boxes: Iterable[TextBox],
    *,
    gap: int = 1,
) -> bytes:
    """Restore only the background pixels owned by one editable text box.

    Connected narration panels can share one automatic polygon.  Cleaning that raw
    polygon used to erase the words in its neighbour before the replacement text was
    redrawn.  Ownership is now derived from the original OCR rectangles, so the
    selected caption cannot modify another caption's source/text core.
    """
    clean = page_inpainted_path(project, page)
    if not clean.exists():
        return image_bytes
    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            image_size = image.size
    except OSError:
        return image_bytes
    values = list(boxes)
    ownership = owned_page_mask(box, values, image_size, gap=max(0, int(gap)))
    if not ownership.any():
        return clean_editor_rectangle(
            project,
            page,
            image_bytes,
            (box.x, box.y, box.x + box.width, box.y + box.height),
            box.boundary_points,
        )
    return restore_mask_from_clean(
        image_bytes,
        clean.read_bytes(),
        ownership,
        feather=1,
        inside_only=True,
    )

def _audit_boxes(
    image_bytes: bytes,
    boxes: Iterable[TextBox],
    *,
    minimum_font: int,
) -> tuple[list[str], int, int, int]:
    boxes = list(boxes)
    _, metrics = render_text_boxes_with_metrics(image_bytes, boxes)
    metric_by_id = {metric.box_id: metric for metric in metrics}
    issues: list[str] = []
    overflow_count = 0
    small_text_count = 0
    overlap_count = 0
    for index, box in enumerate(boxes, 1):
        metric = metric_by_id.get(box.id)
        for issue in _basic_language_issues(box.text):
            issues.append(f"Box {index}: {issue}.")
        max_words = max(3, int(max(1, box.width * box.height) / 4800) + 3)
        for issue in _translation_quality_issues(box.text, box.source_text, max_words):
            label = f"Box {index}: {issue}."
            if label not in issues:
                issues.append(label)
        if metric and metric.overflow > 0:
            overflow_count += 1
            issues.append(f"Box {index}: text exceeds its boundary by {metric.overflow}px.")
        if metric and metric.used_font_size < minimum_font:
            small_text_count += 1
            issues.append(
                f"Box {index}: fitted text is only {metric.used_font_size}px; shorten it or enlarge the boundary."
            )
        if box.width < 12 or box.height < 12:
            issues.append(f"Box {index}: boundary is too small to edit safely.")
    for left in range(len(boxes)):
        a = boxes[left]
        for right in range(left + 1, len(boxes)):
            b = boxes[right]
            overlap = overlap_ratio_smaller(box_shape(a), box_shape(b), gap=0)
            if overlap > 0.08:
                overlap_count += 1
                issues.append(
                    f"Boxes {left + 1} and {right + 1}: physical boundaries overlap by {int(round(overlap * 100))}% of the smaller box."
                )
    return issues, overflow_count, small_text_count, overlap_count


def audit_page(
    project: ProjectManifest,
    page: PageRecord,
    settings: dict[str, Any],
    *,
    save: bool = True,
    deep_grammar: bool = False,
) -> PageAudit:
    issues: list[str] = []
    automatic = project.automatic_path(page)
    final = project.final_path(page)
    prepared = project.path_for(page.prepared_file)
    metadata = page_metadata_path(project, page)
    report_groups = _load_report_groups(project, page)
    if not prepared or not prepared.exists():
        issues.append("The original prepared page is missing.")
    if not automatic or not automatic.exists():
        issues.append("No automatic translation image is available.")
    if not metadata.exists():
        issues.append("OCR region metadata is missing; retranslate this page before using automatic FIX.")

    image_width = image_height = 0
    if final and final.exists():
        try:
            with Image.open(final) as image:
                image_width, image_height = image.size
        except OSError:
            issues.append("The final page image could not be read.")

    minimum_font = max(8, int(settings.get("page_review_min_font", settings.get("box_repair_min_font", 14))))
    untranslated_count = 0
    overflow_count = 0
    small_text_count = 0
    overlap_count = 0
    grammar_items: list[tuple[int, str, str]] = []

    if page.text_boxes and page.edit_base_file:
        base = project.path_for(page.edit_base_file)
        if base and base.exists():
            box_issues, overflow_count, small_text_count, overlap_count = _audit_boxes(
                base.read_bytes(), page.text_boxes, minimum_font=minimum_font
            )
            issues.extend(box_issues)
            untranslated_count = sum(bool(_CJK_RE.search(box.text)) for box in page.text_boxes)
            grammar_items.extend(
                (index, box.source_text, box.text)
                for index, box in enumerate(page.text_boxes, 1)
                if box.text.strip() and not _CJK_RE.search(box.text)
            )
    elif report_groups:
        valid_boxes: list[tuple[int, int, int, int]] = []
        for index, group in enumerate(report_groups, 1):
            bbox = _rect(group.get("bbox", []))
            text_bbox = _rect(group.get("text_bbox", []))
            translation = str(group.get("translation", "")).strip()
            source = str(group.get("source", "")).strip()
            font_size = int(group.get("font_size", 0) or 0)
            overflow = int(group.get("overflow", 0) or 0)
            if not bbox:
                issues.append(f"Detected box {index}: invalid boundary metadata.")
                continue
            valid_boxes.append(bbox)
            if image_width and (bbox[0] < 0 or bbox[1] < 0 or bbox[2] > image_width or bbox[3] > image_height):
                issues.append(f"Detected box {index}: boundary extends outside the page.")
            if text_bbox and (
                text_bbox[0] < bbox[0]
                or text_bbox[1] < bbox[1]
                or text_bbox[2] > bbox[2]
                or text_bbox[3] > bbox[3]
            ):
                overflow_count += 1
                issues.append(f"Detected box {index}: rendered text is not fully contained by the bubble boundary.")
            if overflow > 0:
                overflow_count += 1
                issues.append(f"Detected box {index}: reported text overflow is {overflow}px.")
            if font_size and font_size < minimum_font:
                small_text_count += 1
                issues.append(f"Detected box {index}: text is too small at {font_size}px.")
            basic = _basic_language_issues(translation)
            if any("untranslated" in issue for issue in basic):
                untranslated_count += 1
            for issue in basic:
                issues.append(f"Detected box {index}: {issue}.")
            max_words = max(3, int(max(1, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])) / 4800) + 3)
            for issue in _translation_quality_issues(translation, source, max_words):
                label = f"Detected box {index}: {issue}."
                if label not in issues:
                    issues.append(label)
            if translation and not _CJK_RE.search(translation):
                grammar_items.append((index, source, translation))
        for left in range(len(valid_boxes)):
            for right in range(left + 1, len(valid_boxes)):
                if _intersection_over_smaller(valid_boxes[left], valid_boxes[right]) > 0.55:
                    overlap_count += 1
                    issues.append(f"Detected boxes {left + 1} and {right + 1}: boundaries overlap heavily.")
    elif metadata.exists():
        try:
            regions = load_metadata(metadata)
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            regions = []
            issues.append("OCR region metadata could not be read.")
        for index, region in enumerate(regions, 1):
            if not region.translation.strip():
                issues.append(f"OCR region {index}: no translation was returned.")
            if _CJK_RE.search(region.translation):
                untranslated_count += 1
                issues.append(f"OCR region {index}: untranslated Japanese/CJK remains.")

    if deep_grammar and grammar_items:
        story_memory = StoryMemory.load(memory_path(project.folder))
        try:
            issues.extend(
                _ollama_grammar_review(
                    grammar_items,
                    settings,
                    story_memory.build_context(project.context),
                )
            )
        except Exception as exc:
            issues.append(f"AI grammar/style review could not run: {exc}")

    # Deduplicate while preserving the most useful order.
    deduplicated: list[str] = []
    seen: set[str] = set()
    for issue in issues:
        key = issue.casefold()
        if key not in seen:
            seen.add(key)
            deduplicated.append(issue)
    issues = deduplicated
    severity = min(100, untranslated_count * 25 + overflow_count * 18 + small_text_count * 8 + overlap_count * 12 + len(issues) * 3)
    score = max(0, 100 - severity)
    status = "pass" if not issues else ("warning" if score >= 70 else "needs_fix")
    audit = PageAudit(
        status=status,
        score=score,
        issues=issues,
        box_count=len(page.text_boxes) if page.text_boxes else len(report_groups),
        untranslated_count=untranslated_count,
        overflow_count=overflow_count,
        small_text_count=small_text_count,
        overlap_count=overlap_count,
    )
    if save:
        page.audit_status = audit.status
        page.audit_score = audit.score
        page.audit_issues = list(audit.issues)
        page.audit_checked_at = audit.checked_at
        project.save()
    return audit


def _boxes_from_groups(
    groups: Iterable[dict[str, Any]],
    settings: dict[str, Any],
    original_bytes: bytes = b"",
) -> list[TextBox]:
    boxes: list[TextBox] = []
    font_path = discover_comic_font(str(settings.get("font_path", "")))
    image_size = (0, 0)
    if original_bytes:
        try:
            with Image.open(io.BytesIO(original_bytes)) as original_image:
                image_size = original_image.size
        except OSError:
            image_size = (0, 0)
    for group in groups:
        bbox = _rect(group.get("bbox", []))
        if not bbox:
            continue
        x1, y1, x2, y2 = bbox
        width, height = x2 - x1, y2 - y1
        inset = max(4, min(18, int(min(width, height) * 0.055)))
        is_unboxed = bool(group.get("unboxed", False))
        supplied_points = group.get("boundary_points", [])
        supplied_points = [list(map(int, point[:2])) for point in supplied_points if isinstance(point, (list, tuple)) and len(point) >= 2]
        exclusions: list[object] = [
            existing.boundary_points if len(existing.boundary_points) >= 3 else (
                existing.x, existing.y, existing.x + existing.width, existing.y + existing.height
            )
            for existing in boxes
        ]
        detected = detect_boundary(
            original_bytes,
            bbox,
            exclusion_shapes=exclusions,
            exclusion_gap=2,
        ) if original_bytes and not is_unboxed and not supplied_points else None
        if supplied_points:
            px = [point[0] for point in supplied_points]
            py = [point[1] for point in supplied_points]
            box_x, box_y = min(px), min(py)
            box_width, box_height = max(10, max(px) - box_x + 1), max(10, max(py) - box_y + 1)
            boundary_points = supplied_points
        elif detected and detected.confidence >= 0.20:
            dx1, dy1, dx2, dy2 = detected.bbox
            box_x, box_y = dx1, dy1
            box_width, box_height = max(10, dx2 - dx1), max(10, dy2 - dy1)
            boundary_points = detected.points
        else:
            safe = _rect(group.get("safe_bbox", []))
            if safe:
                sx1, sy1, sx2, sy2 = safe
                box_x, box_y = sx1, sy1
                box_width, box_height = max(10, sx2 - sx1), max(10, sy2 - sy1)
            else:
                box_x, box_y = x1 + inset, y1 + inset
                box_width, box_height = max(10, width - inset * 2), max(10, height - inset * 2)
            boundary_points = []
        try:
            rotation = float(group.get("angle", 0.0) or 0.0)
        except (TypeError, ValueError):
            rotation = 0.0
        rotation = rotation if abs(rotation) <= 35.0 else 0.0
        box = TextBox(
            x=box_x,
            y=box_y,
            width=box_width,
            height=box_height,
            text=str(group.get("translation", "")).strip(),
            font_size=max(8, int(group.get("font_size", 24) or 24)),
            fill=str(group.get("fill", "#000000") or "#000000"),
            stroke=str(group.get("stroke", "#ffffff") or "#ffffff"),
            stroke_width=max(0, int(group.get("stroke_width", 1 if is_unboxed else 0) or 0)),
            align=str(group.get("align", "center") or "center"),
            font_path=str(group.get("font_path", "") or font_path),
            source_text=str(group.get("source", "")).strip(),
            draft_text=str(group.get("draft", "")).strip(),
            auto_fit=True,
            detected_box=bbox,
            boundary_points=boundary_points,
            boundary_mode="auto" if boundary_points else "rectangle",
            rotation=rotation,
            box_kind="sign" if is_unboxed else str(group.get("font_style", "bubble") or "bubble"),
        )
        if boxes and image_size[0] > 0 and image_size[1] > 0:
            separated = subtract_neighbour_shapes(box, boxes, image_size, gap=2)
            if separated and separated.overlap_pixels > 0:
                sx1, sy1, sx2, sy2 = separated.bbox
                box.x, box.y = sx1, sy1
                box.width, box.height = max(1, sx2 - sx1), max(1, sy2 - sy1)
                box.boundary_points = separated.points
                box.boundary_mode = "auto"
            elif separated is None:
                box.issue = "Automatic boundary overlaps a neighbouring text box; adjust it manually."
        boxes.append(box)
    if boxes and image_size[0] > 0 and image_size[1] > 0:
        normalise_automatic_ownership(boxes, image_size, gap=2)
    return boxes


def _rect_iou(a: tuple[int, int, int, int] | None, b: tuple[int, int, int, int] | None) -> float:
    if not a or not b:
        return 0.0
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = max(1, (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter)
    return inter / union


def _preserve_editor_box_choices(existing: list[TextBox], generated: list[TextBox]) -> list[TextBox]:
    """Keep the user's geometry and visual choices while accepting repaired wording.

    FIX PAGE used to discard every TextBox and reconstruct it from detector output,
    which changed fonts and moved boundaries. Match by source/overlap and copy the
    stable editor fields forward.
    """
    unused = list(existing)
    for box in generated:
        best = None
        best_score = 0.0
        source_key = re.sub(r"\s+", "", box.source_text).casefold()
        for candidate in unused:
            candidate_rect = candidate.detected_box or (candidate.x, candidate.y, candidate.x + candidate.width, candidate.y + candidate.height)
            box_rect = box.detected_box or (box.x, box.y, box.x + box.width, box.y + box.height)
            overlap = _rect_iou(candidate_rect, box_rect)
            candidate_key = re.sub(r"\s+", "", candidate.source_text).casefold()
            source_bonus = 0.7 if source_key and candidate_key and source_key == candidate_key else 0.0
            score = overlap + source_bonus
            if score > best_score:
                best, best_score = candidate, score
        if best is None or best_score < 0.22:
            continue
        unused.remove(best)
        box.id = best.id
        box.x, box.y, box.width, box.height = best.x, best.y, best.width, best.height
        box.boundary_points = [list(point) for point in best.boundary_points]
        box.boundary_mode = best.boundary_mode
        box.font_path = best.font_path or box.font_path
        box.font_size = best.font_size
        box.fill = best.fill
        box.stroke = best.stroke
        box.stroke_width = best.stroke_width
        box.align = best.align
        box.rotation = best.rotation
        box.auto_fit = best.auto_fit
        box.box_kind = best.box_kind or box.box_kind
    return generated


def fix_page(
    project: ProjectManifest,
    page: PageRecord,
    settings: dict[str, Any],
) -> PageFixResult:
    original = project.path_for(page.prepared_file)
    automatic = project.automatic_path(page)
    inpainted = page_inpainted_path(project, page)
    metadata = page_metadata_path(project, page)
    missing = [
        label
        for label, path in (
            ("original page", original),
            ("automatic translation", automatic),
            ("clean inpainted page", inpainted),
            ("OCR region metadata", metadata),
        )
        if path is None or not path.exists()
    ]
    if missing:
        raise RuntimeError("Automatic page FIX needs the " + ", ".join(missing) + ". Retranslate this page first.")

    assert original is not None and automatic is not None
    work = page_work_dir(project, page)
    destination = work / "manual-page-fix.png"
    story_memory = StoryMemory.load(memory_path(project.folder))
    effective = dict(settings)
    effective["box_repair_force_retranslate"] = True
    effective["box_repair_retranslate"] = True
    project_notes = project.context.strip()
    if project.glossary.strip():
        project_notes = (project_notes + "\n\nRequired names and terminology:\n" + project.glossary.strip()).strip()
    result = repair_boxed_layout(
        original_path=original,
        backend_output_path=automatic,
        inpainted_path=inpainted,
        metadata_path=metadata,
        destination=destination,
        settings=effective,
        context=story_memory.build_context(
            project_notes,
            current_page=page.index,
            max_chars=int(settings.get("story_context_max_chars", 7600) or 7600),
            previous_page_limit=int(settings.get("story_context_previous_pages", 10) or 10),
        ),
    )
    # The corrected groups become the canonical localisation report so story
    # memory, CHECK PAGE and later editor sessions all read the same validated
    # wording and style/boundary metadata that was actually rendered.
    try:
        page_report_path(project, page).write_text(
            json.dumps({"groups": result.groups, "warnings": result.warnings}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError:
        pass
    boxes = _boxes_from_groups(result.groups, effective, original.read_bytes())
    boxes = _preserve_editor_box_choices(list(page.text_boxes), boxes)
    if not boxes:
        raise RuntimeError(
            "No editable speech bubble or narration box was detected on this page. You can still draw a manual boundary in the editor."
        )

    rectangles: list[tuple[int, int, int, int]] = []
    for group in result.groups:
        physical = _rect(group.get("bbox", []))
        rendered = _rect(group.get("text_bbox", []))
        if physical and rendered:
            rectangles.append((
                min(physical[0], rendered[0]),
                min(physical[1], rendered[1]),
                max(physical[2], rendered[2]),
                max(physical[3], rendered[3]),
            ))
        elif physical:
            rectangles.append(physical)
    base_bytes = restore_regions_from_clean(automatic.read_bytes(), inpainted.read_bytes(), rectangles, feather=2)
    final_bytes, metrics = render_text_boxes_with_metrics(base_bytes, boxes)
    for box in boxes:
        metric = next((item for item in metrics if item.box_id == box.id), None)
        if metric and metric.overflow:
            box.issue = f"Text exceeds the box by {metric.overflow}px"
        elif metric and metric.used_font_size < int(effective.get("box_repair_min_font", 14)):
            box.issue = f"Text fitted at only {metric.used_font_size}px"

    save_page_edit(project, page, base_bytes, final_bytes, boxes)
    audit = audit_page(project, page, effective, save=True)
    report_payload = {
        "page": page.index,
        "audit": asdict(audit),
        "groups": result.groups,
        "warnings": result.warnings,
    }
    try:
        (work / "page-fix-report.json").write_text(
            json.dumps(report_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except OSError:
        pass
    return PageFixResult(page.index, len(boxes), audit, result.warnings)
