from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .translation_quality import CJK_RE, quality_issues, target_allows_cjk


@dataclass(slots=True)
class ArtifactAudit:
    status: str
    score: int
    issues: list[str] = field(default_factory=list)
    source_regions: int = 0
    checked_regions: int = 0
    untranslated_count: int = 0
    overflow_count: int = 0
    small_text_count: int = 0
    overlap_count: int = 0
    prompt_leak_count: int = 0
    empty_count: int = 0


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError, TypeError):
        return {}
    return value if isinstance(value, dict) else {}


def _rect(value: Any) -> tuple[int, int, int, int] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        x1, y1, x2, y2 = [int(round(float(item))) for item in value]
    except (TypeError, ValueError):
        return None
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def _overlap_smaller(a: Sequence[int], b: Sequence[int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    smaller = max(1, min((ax2 - ax1) * (ay2 - ay1), (bx2 - bx1) * (by2 - by1)))
    return intersection / smaller


def _source_key(value: str) -> str:
    return re.sub(r"[\s\W_]+", "", value or "", flags=re.UNICODE)


def _group_covers_region(group_source: str, region_source: str) -> bool:
    group_key = _source_key(group_source)
    region_key = _source_key(region_source)
    if not group_key or not region_key:
        return False
    return region_key in group_key or (len(group_key) >= 3 and group_key in region_key)


def audit_translation_artifacts(
    *,
    metadata_path: Path,
    report_path: Path,
    minimum_font: int = 14,
    target_language: str = "English",
    target_code: str = "ENG",
    image_size: tuple[int, int] | None = None,
) -> ArtifactAudit:
    metadata = _read_json(metadata_path)
    report = _read_json(report_path)
    raw_regions = metadata.get("regions", [])
    raw_groups = report.get("groups", [])
    regions = [item for item in raw_regions if isinstance(item, dict)] if isinstance(raw_regions, list) else []
    groups = [item for item in raw_groups if isinstance(item, dict)] if isinstance(raw_groups, list) else []
    allow_cjk = target_allows_cjk(target_language, target_code)

    issues: list[str] = []
    untranslated = overflow = small = overlap = prompt_leaks = empty = 0
    valid_boxes: list[tuple[int, int, int, int]] = []
    covered_regions: set[int] = set()

    for group_index, group in enumerate(groups, 1):
        source = str(group.get("source", "") or "").strip()
        translation = str(group.get("translation", "") or "").strip()
        bbox = _rect(group.get("bbox"))
        text_bbox = _rect(group.get("text_bbox"))
        if bbox:
            valid_boxes.append(bbox)
            if image_size and (bbox[0] < 0 or bbox[1] < 0 or bbox[2] > image_size[0] or bbox[3] > image_size[1]):
                issues.append(f"Box {group_index}: boundary extends outside the page.")
            if text_bbox and (
                text_bbox[0] < bbox[0] or text_bbox[1] < bbox[1]
                or text_bbox[2] > bbox[2] or text_bbox[3] > bbox[3]
            ):
                overflow += 1
                issues.append(f"Box {group_index}: rendered text is outside its physical boundary.")
        else:
            issues.append(f"Box {group_index}: invalid boundary metadata.")
        reported_overflow = int(group.get("overflow", 0) or 0)
        if reported_overflow > 0:
            overflow += 1
            issues.append(f"Box {group_index}: text overflow is {reported_overflow}px.")
        font_size = int(group.get("font_size", 0) or 0)
        if font_size and font_size < int(minimum_font):
            small += 1
            issues.append(f"Box {group_index}: lettering is too small at {font_size}px.")
        max_words = max(3, int(max(1, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])) / 4800) + 3) if bbox else 24
        group_issues = quality_issues(
            translation,
            source,
            max_words,
            allow_cjk=allow_cjk,
            target_language=target_language,
        )
        for issue in group_issues:
            issues.append(f"Box {group_index}: {issue}.")
            if "Japanese/CJK" in issue:
                untranslated += 1
            if "prompt" in issue:
                prompt_leaks += 1
            if "empty" in issue:
                empty += 1
        for region_index, region in enumerate(regions):
            if _group_covers_region(source, str(region.get("text", "") or "")):
                covered_regions.add(region_index)

    for left in range(len(valid_boxes)):
        for right in range(left + 1, len(valid_boxes)):
            ratio = _overlap_smaller(valid_boxes[left], valid_boxes[right])
            if ratio > 0.55:
                overlap += 1
                issues.append(
                    f"Boxes {left + 1} and {right + 1}: physical boundaries overlap by {int(round(ratio * 100))}% of the smaller box."
                )

    # Regions not replaced by the box-aware pass still rely on the backend's
    # translation and therefore need the same language checks.
    for region_index, region in enumerate(regions, 1):
        if region_index - 1 in covered_regions:
            continue
        source = str(region.get("text", "") or "").strip()
        translation = str(region.get("translation", "") or "").strip()
        if len(_source_key(source)) < 2:
            continue
        coords = _rect(region.get("xyxy"))
        max_words = max(3, int(max(1, (coords[2] - coords[0]) * (coords[3] - coords[1])) / 4800) + 3) if coords else 24
        region_issues = quality_issues(
            translation,
            source,
            max_words,
            allow_cjk=allow_cjk,
            target_language=target_language,
        )
        for issue in region_issues:
            issues.append(f"OCR region {region_index}: {issue}.")
            if "Japanese/CJK" in issue:
                untranslated += 1
            if "prompt" in issue:
                prompt_leaks += 1
            if "empty" in issue:
                empty += 1

    # Deduplicate.
    unique: list[str] = []
    seen: set[str] = set()
    for issue in issues:
        key = issue.casefold()
        if key not in seen:
            seen.add(key)
            unique.append(issue)
    issues = unique

    severity = (
        prompt_leaks * 100
        + untranslated * 30
        + empty * 28
        + overflow * 22
        + overlap * 14
        + small * 8
        + len(issues) * 2
    )
    score = max(0, 100 - min(100, severity))
    fatal = prompt_leaks > 0 or untranslated > 0 or empty > 0 or overflow > 0
    status = "pass" if not issues else ("needs_fix" if fatal or score < 70 else "warning")
    return ArtifactAudit(
        status=status,
        score=score,
        issues=issues,
        source_regions=len(regions),
        checked_regions=len(groups) + max(0, len(regions) - len(covered_regions)),
        untranslated_count=untranslated,
        overflow_count=overflow,
        small_text_count=small,
        overlap_count=overlap,
        prompt_leak_count=prompt_leaks,
        empty_count=empty,
    )
