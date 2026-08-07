"""Interactive per-book HTML report."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from book_analyzer.reporting._util import (
    TEMPLATE_DIR,
    ensure_dir,
    first_present,
    stringify_metadata,
    truncate_text,
    write_json,
)
from book_analyzer.reporting.figures import (
    FigureBundle,
    _ensure_local_plotly,
    generate_book_figures,
    write_figures,
)
from book_analyzer.reporting.written import (
    WrittenReport,
    generate_written_report,
    write_written_report,
)


def _env() -> Environment:
    return Environment(
        loader=FileSystemLoader(str(TEMPLATE_DIR)),
        autoescape=select_autoescape(["html", "xml"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )


def build_book_report_context(
    findings: Mapping[str, Any] | None = None,
    *,
    metadata: Mapping[str, Any] | None = None,
    book_profile: Mapping[str, Any] | None = None,
    tables: Mapping[str, Any] | None = None,
    corpus_context: Mapping[str, Any] | None = None,
    topics_meta: Mapping[str, Any] | None = None,
    written: WrittenReport | None = None,
    figures: FigureBundle | None = None,
    extraction_quality_href: str = "../quality/extraction_report.html",
    smoothing_window: int = 11,
    book_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Assemble the Jinja context for a single-book HTML report."""
    findings = dict(findings or {})
    metadata = dict(metadata or findings.get("metadata") or {})
    book_profile = dict(book_profile or findings.get("book_profile") or {})
    tables = dict(tables or findings.get("tables") or {})
    corpus_context = dict(corpus_context or {})

    if written is None:
        written = generate_written_report(
            findings,
            metadata=metadata,
            book_profile=book_profile,
            corpus_context=corpus_context,
            tables=tables,
            topics_meta=topics_meta,
        )
    if figures is None:
        figures = generate_book_figures(
            findings,
            tables=tables,
            book_id=written.book_id,
            smoothing_window=smoothing_window,
            topics_meta=topics_meta,
            book_dir=book_dir,
        )

    evidence = []
    for section in written.sections:
        for ev in section.evidence:
            evidence.append(
                {
                    **ev,
                    "text": truncate_text(ev.get("text"), 180),
                    "section": section.key,
                }
            )

    return {
        "report_kind": "book",
        "book_id": written.book_id,
        "title": written.title,
        "author": stringify_metadata(
            first_present(metadata, ("author", "creator", "authors"), default=None), default="Unknown"
        ),
        "language": stringify_metadata(
            metadata.get("language") or metadata.get("detected_language"), default=None
        ),
        "metadata": metadata,
        "book_profile": book_profile,
        "written": written.to_dict(),
        "sections": written.to_dict()["sections"],
        "figures": [f.to_dict() for f in figures.figures],
        "figure_map": {f.id: f.to_dict() for f in figures.figures},
        "evidence": evidence[:40],
        "extraction_quality_href": extraction_quality_href,
        "corpus_href": "../../corpus/corpus_report.html",
        "generation_mode": written.generation_mode,
        "offline_note": (
            "This report is designed for offline use. Charts load Plotly from "
            "./assets/plotly.min.js when present; if that file is missing, a CDN "
            "fallback may be attempted and requires network access."
        ),
    }


def render_book_html(context: Mapping[str, Any]) -> str:
    """Render book.html with the given context."""
    template = _env().get_template("book.html")
    return template.render(**context)


def write_book_html_report(
    output_dir: Path | str,
    findings: Mapping[str, Any] | None = None,
    *,
    metadata: Mapping[str, Any] | None = None,
    book_profile: Mapping[str, Any] | None = None,
    tables: Mapping[str, Any] | None = None,
    corpus_context: Mapping[str, Any] | None = None,
    topics_meta: Mapping[str, Any] | None = None,
    smoothing_window: int = 11,
    include_plotlyjs: str | bool = "directory",
) -> dict[str, Path]:
    """Generate written report, figures, and index.html under a book report dir."""
    output_dir = Path(output_dir)
    report_dir = ensure_dir(output_dir)
    book_dir = report_dir.parent
    assets = ensure_dir(report_dir / "assets")
    _ensure_local_plotly(assets)

    # Prefer on-disk extraction quality over a stale findings copy so written
    # confidence claims match the quality report.
    findings = dict(findings or {})
    quality_path = book_dir / "quality" / "extraction_report.json"
    if quality_path.exists():
        try:
            quality = json.loads(quality_path.read_text(encoding="utf-8"))
            if isinstance(quality, Mapping) and quality:
                findings["extraction_quality"] = dict(quality)
        except Exception:  # noqa: BLE001
            pass

    written = generate_written_report(
        findings,
        metadata=metadata,
        book_profile=book_profile,
        corpus_context=corpus_context,
        tables=tables,
        topics_meta=topics_meta,
    )
    write_written_report(written, report_dir)

    figures = generate_book_figures(
        findings,
        tables=tables,
        book_id=written.book_id,
        smoothing_window=smoothing_window,
        topics_meta=topics_meta,
        book_dir=book_dir,
    )
    write_figures(figures, report_dir, include_plotlyjs=include_plotlyjs)

    context = build_book_report_context(
        findings,
        metadata=metadata,
        book_profile=book_profile,
        tables=tables,
        corpus_context=corpus_context,
        topics_meta=topics_meta,
        written=written,
        figures=figures,
        smoothing_window=smoothing_window,
        book_dir=book_dir,
    )
    html = render_book_html(context)
    index_path = report_dir / "index.html"
    index_path.write_text(html, encoding="utf-8")
    write_json(report_dir / "report_context.json", {k: v for k, v in context.items() if k != "figures"})
    # Store figure HTML snippets separately for debugging
    snippets = {f["id"]: f.get("html") for f in context["figures"]}
    (report_dir / "figures" / "snippets.json").write_text(
        json.dumps({k: (v[:200] + "…") if isinstance(v, str) and len(v) > 200 else v for k, v in snippets.items()}),
        encoding="utf-8",
    )
    return {
        "index": index_path,
        "written_md": report_dir / "written_report.md",
        "written_json": report_dir / "written_report.json",
        "figures_dir": report_dir / "figures",
    }
