from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

import httpx

from .localisation_engine import RequestFunction, localise_text
from .translation_quality import model_list


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    source: str
    expected_concepts: tuple[tuple[str, ...], ...]
    max_words: int
    note: str


@dataclass(slots=True)
class BenchmarkModelResult:
    model: str
    score: int = 0
    passed: int = 0
    total: int = 0
    average_latency_ms: int = 0
    outputs: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


# Short dialogue cases exercise ellipsis, character voice, implied subjects and
# concise lettering.  They are deliberately ordinary rather than tied to one
# manga, so the benchmark does not reward memorising a particular title.
ENGLISH_CASES: tuple[BenchmarkCase, ...] = (
    BenchmarkCase(
        "もう、しょうがないな。",
        (("can't be helped", "what am i going to do", "honestly", "geez", "fine"),),
        10,
        "natural exasperation rather than word-for-word Japanese",
    ),
    BenchmarkCase(
        "先に行ってて。すぐ追いつくから。",
        (("ahead", "go on", "go without"), ("catch up", "right behind", "join you")),
        12,
        "two linked beats with the implied subject restored",
    ),
    BenchmarkCase(
        "別にあんたのためじゃないんだからね！",
        (("not", "isn't"), ("for you", "your sake")),
        13,
        "character voice without an explanatory note",
    ),
    BenchmarkCase(
        "まさか、あの人が犯人だったなんて。",
        (("can't believe", "never thought", "no way"), ("culprit", "killer", "criminal", "behind it")),
        14,
        "surprise and revelation",
    ),
    BenchmarkCase(
        "しーっ。誰か来る。",
        (("shh", "quiet"), ("someone", "somebody"), ("coming", "on the way")),
        7,
        "very short suspense dialogue that must fit",
    ),
)


def discover_models(base_url: str, *, timeout: float = 8.0) -> list[str]:
    endpoint = str(base_url or "http://127.0.0.1:11434").rstrip("/") + "/api/tags"
    response = httpx.get(endpoint, timeout=max(2.0, float(timeout)))
    response.raise_for_status()
    payload = response.json()
    rows = payload.get("models", []) if isinstance(payload, dict) else []
    return [str(item.get("name", "")).strip() for item in rows if isinstance(item, dict) and str(item.get("name", "")).strip()]


def _normalise(value: str) -> str:
    value = value.casefold().replace("’", "'")
    return re.sub(r"[^a-z0-9']+", " ", value).strip()


def _concept_coverage(text: str, groups: tuple[tuple[str, ...], ...]) -> tuple[int, list[str]]:
    haystack = _normalise(text)
    missing: list[str] = []
    matched = 0
    for alternatives in groups:
        if any(_normalise(alternative) in haystack for alternative in alternatives):
            matched += 1
        else:
            missing.append(" / ".join(alternatives))
    percent = int(round(100 * matched / max(1, len(groups))))
    return percent, missing


def run_model_benchmark(
    *,
    base_url: str,
    models: Iterable[str] | None = None,
    target_language: str = "English",
    target_code: str = "ENG",
    hardware_mode: str = "auto",
    timeout: float = 150.0,
    requester: RequestFunction | None = None,
    cases: Iterable[BenchmarkCase] = ENGLISH_CASES,
    maximum_models: int = 4,
) -> dict[str, Any]:
    """Rank installed models with deterministic manga-localisation checks.

    This is a calibration test, not a claim of perfect literary judgement. It
    combines Torii's hard safety/length validation with expected meaning checks
    for short Japanese dialogue and records every output for user review.
    """

    requested = list(models or [])
    if not requested:
        requested = discover_models(base_url)
    candidates = model_list("", requested, limit=max(1, min(8, int(maximum_models))))
    if not candidates:
        raise RuntimeError("No installed Ollama models were found to benchmark.")
    case_list = list(cases)
    if not case_list:
        raise ValueError("The benchmark requires at least one test case.")

    results: list[BenchmarkModelResult] = []
    started = time.time()
    for model in candidates:
        row = BenchmarkModelResult(model=model, total=len(case_list))
        latencies: list[int] = []
        earned = 0.0
        for case in case_list:
            case_started = time.perf_counter()
            outcome = localise_text(
                case.source,
                base_url=base_url,
                primary_model=model,
                max_words=case.max_words,
                target_language=target_language,
                target_code=target_code,
                attempts=2,
                consensus=False,
                timeout=timeout,
                hardware_mode=hardware_mode,
                requester=requester,
            )
            latency_ms = int(round((time.perf_counter() - case_started) * 1000))
            latencies.append(latency_ms)
            coverage, missing = _concept_coverage(outcome.text, case.expected_concepts)
            hard_safe = bool(outcome.text.strip()) and not any(
                warning for warning in outcome.warnings if "review failed" not in warning.casefold()
            )
            # Hard validation has priority; semantic coverage differentiates two
            # otherwise valid candidates. A tiny latency tie-breaker prevents a
            # much slower model winning on an equal-quality result.
            quality_component = max(0, min(100, int(outcome.score))) * 0.55
            meaning_component = coverage * 0.45
            case_score = quality_component + meaning_component if hard_safe else 0.0
            case_score = max(0.0, case_score - min(4.0, latency_ms / 120000.0))
            earned += case_score
            passed = hard_safe and coverage == 100 and outcome.score >= 80
            if passed:
                row.passed += 1
            if outcome.warnings:
                row.errors.extend(str(item) for item in outcome.warnings)
            row.outputs.append({
                "source": case.source,
                "output": outcome.text,
                "model": outcome.model or model,
                "static_score": outcome.score,
                "meaning_coverage": coverage,
                "missing_concepts": missing,
                "passed": passed,
                "latency_ms": latency_ms,
                "note": case.note,
            })
        row.score = int(round(earned / max(1, len(case_list))))
        row.average_latency_ms = int(round(sum(latencies) / max(1, len(latencies))))
        # Deduplicate errors to keep the UI readable.
        row.errors = list(dict.fromkeys(row.errors))
        results.append(row)

    results.sort(key=lambda item: (item.score, item.passed, -item.average_latency_ms), reverse=True)
    return {
        "status": "PASS" if results and results[0].passed == results[0].total else "REVIEW",
        "best_model": results[0].model if results else "",
        "models_tested": len(results),
        "cases_per_model": len(case_list),
        "elapsed_seconds": round(time.time() - started, 2),
        "results": [asdict(item) for item in results],
    }


def benchmark_report_text(report: dict[str, Any]) -> str:
    lines = [
        "Torii Kado local-model benchmark",
        f"Status: {report.get('status', 'UNKNOWN')}",
        f"Best model: {report.get('best_model', '')}",
        "",
    ]
    for row in report.get("results", []):
        if not isinstance(row, dict):
            continue
        lines.append(
            f"{row.get('model', '')}: {row.get('score', 0)}/100; "
            f"{row.get('passed', 0)}/{row.get('total', 0)} cases passed; "
            f"average {row.get('average_latency_ms', 0)} ms"
        )
        for output in row.get("outputs", []):
            if isinstance(output, dict):
                lines.append(f"  {output.get('source', '')} -> {output.get('output', '')}")
                if output.get("missing_concepts"):
                    lines.append("    Missing: " + ", ".join(output["missing_concepts"]))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def save_benchmark_report(report: dict[str, Any], json_path: Any, text_path: Any | None = None) -> None:
    from pathlib import Path

    json_target = Path(json_path)
    json_target.parent.mkdir(parents=True, exist_ok=True)
    json_target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if text_path is not None:
        text_target = Path(text_path)
        text_target.parent.mkdir(parents=True, exist_ok=True)
        text_target.write_text(benchmark_report_text(report), encoding="utf-8")
