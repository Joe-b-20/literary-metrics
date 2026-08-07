"""Extraction quality HTML + JSON reports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from book_analyzer.reporting._util import (
    TEMPLATE_DIR,
    ensure_dir,
    stringify_metadata,
    truncate_text,
    write_json,
)


def _env() -> Environment:
    return Environment(
        loader=FileSystemLoader(str(TEMPLATE_DIR)),
        autoescape=select_autoescape(["html", "xml"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )


def build_extraction_quality_payload(
    quality: Mapping[str, Any] | None = None,
    *,
    book_id: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Normalize extraction-quality information into a stable schema."""
    quality = dict(quality or {})
    metadata = dict(metadata or {})
    book_id = str(book_id or quality.get("book_id") or metadata.get("book_id") or "unknown")

    spine = quality.get("spine") or quality.get("spine_order") or []
    navigation = quality.get("navigation") or quality.get("nav") or {}
    sections = quality.get("sections") or quality.get("reconstructed_sections") or []
    boundaries = quality.get("chapter_boundaries") or quality.get("boundaries") or []
    warnings = list(quality.get("warnings") or [])
    samples = quality.get("samples") or {}

    begin = _normalize_samples(samples.get("begin") or samples.get("beginning") or quality.get("sample_begin"))
    middle = _normalize_samples(samples.get("middle") or quality.get("sample_middle"))
    end = _normalize_samples(samples.get("end") or quality.get("sample_end"))

    checks = {
        "empty_or_suspicious_sections": quality.get("empty_or_suspicious_sections")
        or quality.get("suspicious_sections")
        or [],
        "duplicates": quality.get("duplicates") or quality.get("duplicate_detection") or [],
        "excluded_material": quality.get("excluded_material") or quality.get("excluded") or [],
        "retained_front_back_matter": quality.get("retained_front_back_matter")
        or quality.get("front_back_matter")
        or [],
        "unresolved_anchors": quality.get("unresolved_anchors") or [],
        "parse_warnings": quality.get("parse_warnings") or [],
        "encoding_warnings": quality.get("encoding_warnings") or quality.get("character_encoding_warnings") or [],
        "text_length_checks": quality.get("text_length_checks") or quality.get("length_checks") or {},
        "possible_missing_content": quality.get("possible_missing_content") or [],
        "possible_repeated_content": quality.get("possible_repeated_content") or [],
        "confidence_notes": quality.get("confidence_notes") or quality.get("ambiguity_notes") or [],
    }

    warning_signal_count = len(warnings) + sum(
        len(v) if isinstance(v, list) else (1 if v else 0)
        for k, v in checks.items()
        if k.endswith("warnings") or k.startswith("possible_")
    )

    validation = dict(quality.get("validation") or {})
    if not validation and quality.get("validation_ok") is not None:
        validation = {"ok": bool(quality.get("validation_ok"))}

    success = quality.get("success")
    if success is None and quality.get("ok") is not None:
        success = bool(quality.get("ok"))

    n_sections = _as_int(quality.get("n_sections"), quality.get("section_count"), default=len(sections))
    n_chapters = _as_int(quality.get("n_chapters"), quality.get("chapter_count"))
    n_paragraphs = _as_int(quality.get("n_paragraphs"))
    n_sentences = _as_int(quality.get("n_sentences"))
    n_excluded = _as_int(
        quality.get("n_excluded"), quality.get("excluded_count"), default=len(checks["excluded_material"])
    )
    n_warnings = _as_int(quality.get("n_warnings"), default=warning_signal_count)

    overall = quality.get("overall_confidence") or quality.get("confidence")
    structure_status = (
        quality.get("structure_status")
        or (quality.get("structure_gate") or {}).get("structure_status")
    )
    structure_gate = dict(quality.get("structure_gate") or {})
    if structure_status and "structure_status" not in structure_gate:
        structure_gate["structure_status"] = structure_status

    if overall is None:
        has_content = bool(spine) and bool(sections)
        if success is False or validation.get("ok") is False or not has_content:
            overall = "low"
        elif warning_signal_count == 0:
            overall = "high"
        elif warning_signal_count < 5:
            overall = "medium"
        else:
            overall = "low"

    # Chapter-structure gate always wins over heuristic "high" confidence.
    if structure_status == "failed_structure":
        overall = "low"
    elif structure_status in {"degraded", "unavailable"} and overall == "high":
        overall = "medium"

    title = _as_title(metadata.get("title")) or _as_title(quality.get("title")) or book_id

    raw_source = metadata.get("source_path") or quality.get("source_path")
    # Display filename only — avoid leaking absolute local paths in HTML reports.
    source_display = Path(str(raw_source)).name if raw_source else None

    return {
        "schema_version": "1.0.0",
        "book_id": book_id,
        "title": title,
        "source_path": source_display,
        "epub_files_discovered": quality.get("epub_files_discovered")
        or quality.get("source_documents")
        or quality.get("manifest_items")
        or [],
        "n_source_documents": quality.get("n_source_documents")
        or len(quality.get("source_documents") or quality.get("epub_files_discovered") or []),
        "spine": spine,
        "navigation": navigation,
        "reconstructed_sections": sections,
        "chapter_boundaries": boundaries,
        "samples": {
            "begin": begin,
            "middle": middle,
            "end": end,
        },
        "checks": checks,
        "warnings": warnings,
        "validation": validation,
        "success": success,
        "n_sections": n_sections,
        "n_chapters": n_chapters,
        "n_paragraphs": n_paragraphs,
        "n_sentences": n_sentences,
        "n_excluded": n_excluded,
        "n_warnings": n_warnings,
        "overall_confidence": overall,
        "structure_status": structure_status or structure_gate.get("structure_status"),
        "structure_gate": structure_gate,
        "summary": quality.get("summary")
        or _default_summary(spine, sections, boundaries, warnings, overall, structure_status),
        "book_report_href": "../report/index.html",
    }


def _as_int(*candidates: Any, default: int = 0) -> int:
    for value in candidates:
        if value is None:
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return default


def _as_title(value: Any) -> str | None:
    """Stringify a metadata field that may be a raw ``MetadataValue`` dict."""
    text = stringify_metadata(value, default=None)
    if text is None:
        return None
    text = str(text).strip()
    return text or None


def render_extraction_quality_html(payload: Mapping[str, Any]) -> str:
    return _env().get_template("extraction_quality.html").render(**payload, report_kind="extraction")


def write_extraction_quality_report(
    output_dir: Path | str,
    quality: Mapping[str, Any] | None = None,
    *,
    book_id: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    basename: str = "extraction_report",
) -> dict[str, Path]:
    """Write extraction_report.json and extraction_report.html."""
    output_dir = Path(output_dir)
    ensure_dir(output_dir)
    payload = build_extraction_quality_payload(quality, book_id=book_id, metadata=metadata)
    json_path = write_json(output_dir / f"{basename}.json", payload)
    html_path = output_dir / f"{basename}.html"
    html_path.write_text(render_extraction_quality_html(payload), encoding="utf-8")
    # Also emit warnings.jsonl companion when warnings exist
    warnings_path = output_dir / "warnings.jsonl"
    lines = []
    for w in payload.get("warnings") or []:
        if isinstance(w, Mapping):
            lines.append(json_dumps(w))
        else:
            lines.append(json_dumps({"message": str(w)}))
    if lines:
        warnings_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"json": json_path, "html": html_path, "warnings": warnings_path if lines else json_path}


def json_dumps(obj: Any) -> str:
    import json

    return json.dumps(obj, ensure_ascii=False, default=str)


def _normalize_samples(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [{"text": truncate_text(raw, 400), "passage_id": None}]
    if isinstance(raw, Mapping):
        return [
            {
                "passage_id": raw.get("passage_id") or raw.get("section_id"),
                "text": truncate_text(raw.get("text") or raw.get("excerpt"), 400),
                "label": raw.get("label"),
            }
        ]
    if isinstance(raw, Sequence):
        out = []
        for item in raw:
            if isinstance(item, str):
                out.append({"text": truncate_text(item, 400), "passage_id": None})
            elif isinstance(item, Mapping):
                out.append(
                    {
                        "passage_id": item.get("passage_id") or item.get("section_id"),
                        "text": truncate_text(item.get("text") or item.get("excerpt"), 400),
                        "label": item.get("label"),
                    }
                )
        return out
    return [{"text": truncate_text(str(raw), 400), "passage_id": None}]


def _default_summary(
    spine: Any,
    sections: Any,
    boundaries: Any,
    warnings: Sequence[Any],
    overall: Any,
    structure_status: Any = None,
) -> str:
    n_spine = len(spine) if isinstance(spine, Sequence) and not isinstance(spine, (str, bytes)) else 0
    n_sec = len(sections) if isinstance(sections, Sequence) and not isinstance(sections, (str, bytes)) else 0
    n_bound = len(boundaries) if isinstance(boundaries, Sequence) and not isinstance(boundaries, (str, bytes)) else 0
    structure_bit = f"; structure_status={structure_status}" if structure_status else ""
    return (
        f"Spine items={n_spine}; reconstructed sections={n_sec}; "
        f"chapter-boundary decisions={n_bound}; warnings={len(warnings)}; "
        f"overall confidence={overall}{structure_bit}."
    )
