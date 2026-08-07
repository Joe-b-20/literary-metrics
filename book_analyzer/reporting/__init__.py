"""Report generation: written text, figures, HTML, extraction quality."""

from __future__ import annotations

from pathlib import Path

from book_analyzer.reporting.book_html import (
    build_book_report_context,
    render_book_html,
    write_book_html_report,
)
from book_analyzer.reporting.corpus_html import (
    build_corpus_report_context,
    render_corpus_html,
    write_corpus_html_report,
)
from book_analyzer.reporting.extraction_quality import (
    build_extraction_quality_payload,
    render_extraction_quality_html,
    write_extraction_quality_report,
)
from book_analyzer.reporting.figures import (
    FigureBundle,
    FigureResult,
    generate_book_figures,
    resolve_include_plotlyjs,
    write_figures,
)
from book_analyzer.reporting.written import (
    WrittenReport,
    generate_written_report,
    write_written_report,
)

__all__ = [
    "WrittenReport",
    "generate_written_report",
    "write_written_report",
    "FigureBundle",
    "FigureResult",
    "generate_book_figures",
    "write_figures",
    "resolve_include_plotlyjs",
    "build_book_report_context",
    "render_book_html",
    "write_book_html_report",
    "build_corpus_report_context",
    "render_corpus_html",
    "write_corpus_html_report",
    "build_extraction_quality_payload",
    "render_extraction_quality_html",
    "write_extraction_quality_report",
    "rebuild_reports_from_outputs",
]


def rebuild_reports_from_outputs(
    outputs_dir: str | Path,
    *,
    book_ids: list[str] | None = None,
    smoothing_window: int = 11,
    include_plotlyjs: str | bool = "directory",
) -> dict:
    """Rebuild HTML/written reports from existing per-book analysis artifacts.

    Expects layout under ``outputs/books/<book_id>/`` with optional
    ``analysis/findings.json``, ``metadata/book_metadata.json``, etc.
    """
    outputs_dir = Path(outputs_dir)
    books_dir = outputs_dir / "books"
    corpus_books: list[dict] = []
    rebuilt: list[str] = []

    if not books_dir.is_dir():
        return {"rebuilt": [], "corpus": None, "error": f"No books directory at {books_dir}"}

    targets = sorted(p for p in books_dir.iterdir() if p.is_dir())
    if book_ids:
        wanted = set(book_ids)
        targets = [p for p in targets if p.name in wanted]

    for book_dir in targets:
        book_id = book_dir.name
        findings = _load_json(book_dir / "analysis" / "findings.json") or {}
        metadata = _load_json(book_dir / "metadata" / "book_metadata.json") or findings.get("metadata") or {}
        profile = _load_json(book_dir / "analysis" / "book_profile.json") or findings.get("book_profile") or {}
        quality = _load_json(book_dir / "quality" / "extraction_report.json") or findings.get("extraction_quality") or {}
        if quality:
            findings = {**findings, "extraction_quality": quality}
        tables = _load_tables(book_dir / "analysis")
        tables.update(_load_tables(book_dir / "text", names=("chapters", "sentences", "paragraphs")))
        topics_meta = _load_json(book_dir / "analysis" / "topics_meta.json")
        if "book_id" not in findings:
            findings["book_id"] = book_id
        if "metadata" not in findings:
            findings["metadata"] = metadata
        fp = _load_json(book_dir / "analysis" / "fingerprint.json")
        if fp is not None and "fingerprint" not in findings:
            findings["fingerprint"] = fp

        write_extraction_quality_report(
            book_dir / "quality",
            quality,
            book_id=book_id,
            metadata=metadata,
        )
        write_book_html_report(
            book_dir / "report",
            findings,
            metadata=metadata,
            book_profile=profile,
            tables=tables,
            topics_meta=topics_meta,
            smoothing_window=smoothing_window,
            include_plotlyjs=include_plotlyjs,
        )
        corpus_books.append(
            {
                "book_id": book_id,
                "title": _stringify_meta(metadata.get("title")) or book_id,
                "author": _stringify_meta(
                    metadata.get("author")
                    or metadata.get("authors")
                    or metadata.get("creator")
                    or metadata.get("creators")
                )
                or "Unknown",
                "status": metadata.get("status") or findings.get("status") or "completed",
                "extraction_status": quality.get("overall_confidence") or "n/a",
                "n_words": _as_count(
                    metadata.get("word_count")
                    if metadata.get("word_count") is not None
                    else metadata.get("n_words")
                    if metadata.get("n_words") is not None
                    else profile.get("n_words")
                ),
                "n_chapters": _as_count(
                    metadata.get("n_chapters")
                    if metadata.get("n_chapters") is not None
                    else profile.get("n_chapters")
                ),
                "language": _stringify_meta(metadata.get("language") or metadata.get("detected_language")),
                "duplicate_of": metadata.get("duplicate_of"),
                "tags": (["likely_duplicate"] if metadata.get("duplicate_of") else []),
            }
        )
        rebuilt.append(book_id)

    corpus_dir = outputs_dir / "corpus"
    corpus_payload = {
        "title": "Corpus report",
        "books": corpus_books,
        "summary": {"n_books": len(corpus_books)},
        "duplicates": [b for b in corpus_books if b.get("duplicate_of")],
    }
    # Merge optional corpus artifacts if present
    for name in ("book_comparisons.parquet", "book_fingerprints.parquet"):
        path = corpus_dir / name
        if path.exists():
            try:
                import pandas as pd

                key = "comparisons" if "comparisons" in name else "fingerprints"
                corpus_payload[key] = pd.read_parquet(path)
            except Exception:
                pass
    for name in ("clusters.json", "outliers.json", "nearest_neighbors.json", "patterns.json", "duplicates.json"):
        path = corpus_dir / name
        data = _load_json(path)
        if data is not None:
            corpus_payload[name.replace(".json", "")] = data

    paths = write_corpus_html_report(corpus_dir, corpus_payload)
    return {"rebuilt": rebuilt, "corpus": str(paths["corpus_report"])}


def _load_json(path: Path):
    import json
    from pathlib import Path

    path = Path(path)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _load_tables(source_dir: Path, *, names: tuple[str, ...] | None = None) -> dict:
    """Load ``*.parquet`` files from ``source_dir`` keyed by filename stem.

    ``names`` optionally restricts loading to specific stems (e.g. when scanning
    ``text/`` for just ``chapters``/``sentences``, skipping paragraphs/sections/etc.).
    """
    from pathlib import Path

    source_dir = Path(source_dir)
    tables: dict = {}
    if not source_dir.is_dir():
        return tables
    try:
        import pandas as pd
    except Exception:
        return tables
    for path in source_dir.glob("*.parquet"):
        if names is not None and path.stem not in names:
            continue
        try:
            tables[path.stem] = pd.read_parquet(path)
        except Exception:
            continue
    return tables


def _stringify_meta(value) -> str | None:
    from book_analyzer.reporting._util import stringify_metadata

    return stringify_metadata(value, default=None)


def _as_count(value) -> int | None:
    from book_analyzer.reporting._util import safe_float

    num = safe_float(value)
    if num is None:
        return None
    try:
        return int(num)
    except (TypeError, ValueError, OverflowError):
        return None
