"""Build and persist ``outputs/validation_summary.json``.

:func:`build_validation_summary` inspects an existing ``outputs/`` tree
without recomputing any analysis. It is intended to be cheap enough to run
after every full pipeline run (see ``PipelineRunner.run``) and on demand via
``book-analyzer validate``.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from book_analyzer.persistence.io import read_json, write_json
from book_analyzer.persistence.paths import OutputLayout, ensure_layout
from book_analyzer.validation import checks

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "1.0"

# Low-coverage structure signal used to flag a book's extraction as suspicious
# even when it did not hit a hard structure_gate failure.
_LOW_COVERAGE_THRESHOLD = 0.5


def _layout_for(output_dir: Path | str | OutputLayout) -> OutputLayout:
    if isinstance(output_dir, OutputLayout):
        return output_dir
    root = Path(output_dir)
    if root.exists():
        return OutputLayout(root=root.resolve())
    # Validation must work even when called before any run created the tree
    # (e.g. an empty/nonexistent outputs dir) — report zero books rather than
    # raising, but do not create directories as a side effect of validation.
    return OutputLayout(root=root.resolve())


def _per_book_summary(layout: OutputLayout, book_id: str) -> dict[str, Any]:
    text_dir = layout.book_text_dir(book_id)
    analysis_dir = layout.book_analysis_dir(book_id)
    embeddings_dir = layout.book_embeddings_dir(book_id)
    quality_dir = layout.book_quality_dir(book_id)
    report_dir = layout.book_report_dir(book_id)
    meta_dir = layout.book_metadata_dir(book_id)

    missing_artifacts: list[str] = []
    corrupt_artifacts: list[str] = []

    extraction_report, ext_err = checks.read_json_safe(quality_dir / "extraction_report.json")
    if ext_err:
        corrupt_artifacts.append(ext_err)
    elif extraction_report is None:
        missing_artifacts.append(str(quality_dir / "extraction_report.json"))

    book_meta, meta_err = checks.read_json_safe(meta_dir / "book_metadata.json")
    if meta_err:
        corrupt_artifacts.append(meta_err)

    sentences_frame, sent_err = checks.read_parquet_safe(text_dir / "sentences.parquet")
    if sent_err:
        corrupt_artifacts.append(sent_err)
    elif sentences_frame is None:
        missing_artifacts.append(str(text_dir / "sentences.parquet"))

    paragraphs_frame, para_err = checks.read_parquet_safe(text_dir / "paragraphs.parquet")
    if para_err:
        corrupt_artifacts.append(para_err)
    elif paragraphs_frame is None:
        missing_artifacts.append(str(text_dir / "paragraphs.parquet"))

    source_text = checks.check_source_text_preserved(text_dir)
    if not source_text["present"] or source_text["n_chars"] == 0:
        missing_artifacts.append(str(text_dir / "preserved_book.txt"))

    sentence_uniqueness = checks.check_id_uniqueness(sentences_frame, "sentence_id")
    paragraph_uniqueness = checks.check_id_uniqueness(paragraphs_frame, "paragraph_id")

    valid_sentence_ids: set[str] = set()
    if sentences_frame is not None and "sentence_id" in getattr(sentences_frame, "columns", []):
        valid_sentence_ids = set(sentences_frame["sentence_id"].dropna().astype(str).tolist())

    orphan_by_stem: dict[str, Any] = {}
    n_failed_joins = 0
    for path in checks.analysis_parquet_files(analysis_dir):
        frame, err = checks.read_parquet_safe(path)
        if err:
            corrupt_artifacts.append(err)
            continue
        result = checks.check_orphan_ids(frame, valid_sentence_ids, id_col="sentence_id")
        if result["checked"]:
            orphan_by_stem[path.stem] = result
            n_failed_joins += result["n_orphans"]

    analysis_meta_statuses = checks.check_analysis_meta_statuses(analysis_dir)
    embeddings_alignment = checks.check_embeddings_alignment(embeddings_dir)
    report_presence = checks.check_report_presence(report_dir)
    if not report_presence["html_present"]:
        missing_artifacts.append(str(report_dir / "index.html"))

    n_sentences_total = int(sentence_uniqueness["n"])
    n_sentences_analyzed = 0
    if sentences_frame is not None and "included_in_analysis" in getattr(sentences_frame, "columns", []):
        n_sentences_analyzed = int(sentences_frame["included_in_analysis"].fillna(True).astype(bool).sum())
    else:
        n_sentences_analyzed = n_sentences_total

    stale_hint = None
    source_path = (book_meta or {}).get("source_path") if isinstance(book_meta, dict) else None
    if source_path:
        stale_hint = checks.check_stale_cache_hint(source_path, text_dir / "sentences.parquet")

    return {
        "structure": checks.check_structure(extraction_report),
        "source_coverage_warnings": checks.check_source_coverage_warnings(extraction_report),
        "duplicated_text_warning_count": checks.check_duplicated_text_warning_count(extraction_report),
        "excluded_text_fraction": checks.check_excluded_text_fraction(extraction_report),
        "n_sentences_total": n_sentences_total,
        "n_sentences_analyzed": n_sentences_analyzed,
        "n_paragraphs_total": int(paragraph_uniqueness["n"]),
        "sentence_ids_unique": sentence_uniqueness["unique"],
        "paragraph_ids_unique": paragraph_uniqueness["unique"],
        "duplicate_sentence_id_examples": sentence_uniqueness["examples"],
        "duplicate_paragraph_id_examples": paragraph_uniqueness["examples"],
        "orphan_sentence_ids": orphan_by_stem,
        "failed_joins": n_failed_joins,
        "analysis_row_counts": checks.analysis_row_counts(analysis_dir),
        "embeddings": embeddings_alignment,
        "report_present": report_presence["html_present"],
        "written_report_present": report_presence["written_present"],
        "unavailable_analyses": analysis_meta_statuses["unavailable"],
        "partial_analyses": analysis_meta_statuses["partial"],
        "failed_analyses": analysis_meta_statuses["failed"],
        "missing_artifacts": missing_artifacts,
        "corrupt_artifacts": corrupt_artifacts,
        "stale_cache_hint": stale_hint,
    }


def _run_summary_section(layout: OutputLayout) -> dict[str, Any]:
    manifest, manifest_err = checks.read_json_safe(layout.run_manifest)
    run_summary, summary_err = checks.read_json_safe(layout.run_summary)

    stage_status_counts: dict[str, int] = {}
    stages_by_status: dict[str, list[dict[str, Any]]] = {
        "failed": [],
        "unavailable": [],
        "partial": [],
    }
    if isinstance(run_summary, dict):
        for result in run_summary.get("results") or []:
            if not isinstance(result, dict):
                continue
            status = result.get("status")
            stage_status_counts[status] = stage_status_counts.get(status, 0) + 1
            if status in stages_by_status:
                stages_by_status[status].append(
                    {"stage": result.get("stage"), "book_id": result.get("book_id"), "message": result.get("message")}
                )

    return {
        "run_manifest_present": manifest is not None,
        "run_manifest_error": manifest_err,
        "run_summary_present": run_summary is not None,
        "run_summary_error": summary_err,
        "status": manifest.get("status") if isinstance(manifest, dict) else None,
        "n_failures": (run_summary or {}).get("n_failures") if isinstance(run_summary, dict) else None,
        "stage_status_counts": stage_status_counts,
        "stages_by_status": stages_by_status,
    }


def _database_section(layout: OutputLayout) -> dict[str, Any]:
    result = checks.check_catalog_duckdb(layout.catalog_db)
    result["path"] = str(layout.catalog_db)
    return result


def _corpus_section(layout: OutputLayout) -> dict[str, Any]:
    similarity_dir = layout.corpus_dir / "similarity_matrices"
    axes = checks.check_corpus_axes(similarity_dir)
    comparisons_frame, cmp_err = checks.read_parquet_safe(layout.corpus_dir / "book_comparisons.parquet")
    corpus_report = layout.corpus_dir / "corpus_report.html"
    return {
        "similarity_matrices_present": similarity_dir.is_dir() and any(similarity_dir.glob("*.parquet")),
        "axes": axes,
        "book_comparisons_rows": 0 if comparisons_frame is None else len(comparisons_frame),
        "book_comparisons_error": cmp_err,
        "corpus_report_present": corpus_report.exists() and corpus_report.stat().st_size > 0,
    }


def _aggregate(per_book: dict[str, dict[str, Any]]) -> dict[str, Any]:
    n_sentences_analyzed_total = sum(b["n_sentences_analyzed"] for b in per_book.values())
    n_orphan_total = sum(b["failed_joins"] for b in per_book.values())

    row_counts: dict[str, int] = {}
    for book in per_book.values():
        for stem, n in book["analysis_row_counts"].items():
            row_counts[stem] = row_counts.get(stem, 0) + n

    def _count_books_by(key: str) -> dict[str, int]:
        counts: dict[str, int] = {}
        for book in per_book.values():
            for stem in book[key]:
                counts[stem] = counts.get(stem, 0) + 1
        return counts

    return {
        "n_sentences_analyzed_total": n_sentences_analyzed_total,
        "n_failed_joins_total": n_orphan_total,
        "analysis_row_counts": row_counts,
        "unavailable_analyses_book_counts": _count_books_by("unavailable_analyses"),
        "partial_analyses_book_counts": _count_books_by("partial_analyses"),
        "failed_analyses_book_counts": _count_books_by("failed_analyses"),
    }


def _collect_issues(per_book: dict[str, dict[str, Any]], corpus: dict[str, Any]) -> dict[str, list[str]]:
    issues: dict[str, list[str]] = {
        "missing_artifacts": [],
        "corrupt_artifacts": [],
        "invalid_ids_or_joins": [],
        "missing_embeddings": [],
        "suspicious_extraction": [],
        "unavailable_analyses": [],
        "stale_cache_hints": [],
        "report_problems": [],
        "corpus_inconsistencies": [],
    }
    for book_id, book in per_book.items():
        for path in book["missing_artifacts"]:
            issues["missing_artifacts"].append(f"{book_id}: {path}")
        for err in book["corrupt_artifacts"]:
            issues["corrupt_artifacts"].append(f"{book_id}: {err}")
        if not book["sentence_ids_unique"]:
            issues["invalid_ids_or_joins"].append(
                f"{book_id}: duplicate sentence_id(s) {book['duplicate_sentence_id_examples']}"
            )
        if not book["paragraph_ids_unique"]:
            issues["invalid_ids_or_joins"].append(
                f"{book_id}: duplicate paragraph_id(s) {book['duplicate_paragraph_id_examples']}"
            )
        for stem, orphan in book["orphan_sentence_ids"].items():
            if orphan["n_orphans"]:
                issues["invalid_ids_or_joins"].append(
                    f"{book_id}/{stem}: {orphan['n_orphans']} orphan sentence_id(s) "
                    f"(e.g. {orphan['examples'][:3]})"
                )
        for level, entry in book["embeddings"].items():
            if entry.get("available") and not entry.get("aligned", True):
                issues["missing_embeddings"].append(
                    f"{book_id}/{level}: embedding count mismatch "
                    f"(meta={entry.get('n_meta')}, npy={entry.get('n_npy')}, index={entry.get('n_index')})"
                )
            if entry.get("npy_error"):
                issues["missing_embeddings"].append(f"{book_id}/{level}: {entry['npy_error']}")
        for warning in book["source_coverage_warnings"]:
            issues["suspicious_extraction"].append(f"{book_id}: {warning}")
        structure_status = book["structure"].get("structure_status")
        if structure_status in {"failed", "failed_structure"}:
            issues["suspicious_extraction"].append(
                f"{book_id}: structure_status={structure_status}"
            )
        topology = (book["structure"].get("topology") or {}) if isinstance(book.get("structure"), dict) else {}
        unmatched = topology.get("unmatched_strong_nav_headings") or []
        expected_n = topology.get("expected_strong_heading_count") or 0
        if expected_n >= 3 and unmatched and len(unmatched) / expected_n >= 0.5:
            issues["suspicious_extraction"].append(
                f"{book_id}: topology nav mismatch unmatched={unmatched[:5]}"
            )
        for stem in book["unavailable_analyses"]:
            issues["unavailable_analyses"].append(f"{book_id}/{stem}: unavailable")
        for stem in book["failed_analyses"]:
            issues["unavailable_analyses"].append(f"{book_id}/{stem}: failed")
        if book["stale_cache_hint"]:
            issues["stale_cache_hints"].append(f"{book_id}: {book['stale_cache_hint']}")
        if not book["report_present"]:
            issues["report_problems"].append(f"{book_id}: report/index.html missing or empty")

    for axis, info in corpus.get("axes", {}).items():
        if info.get("error"):
            issues["corpus_inconsistencies"].append(f"similarity_matrices/{axis}: {info['error']}")
        elif info.get("off_diagonal_non_nan_fraction") == 0:
            issues["corpus_inconsistencies"].append(f"similarity axis '{axis}' has no populated off-diagonal pairs")
    if corpus.get("book_comparisons_error"):
        issues["corpus_inconsistencies"].append(corpus["book_comparisons_error"])

    return issues


def _trust_gate(
    per_book: dict[str, dict[str, Any]],
    database: dict[str, Any],
    n_books_discovered: int,
) -> tuple[bool, list[str]]:
    """Hard integrity blockers (duplicate IDs, corrupt artifacts, empty corpus).

    Structural caveats and language-support gaps are tracked separately in
    :func:`_readiness_model` — they must not be silently ignored, but they also
    must not equate "structure uncertain" with "sentence metrics are garbage".
    """
    blockers: list[str] = []
    if n_books_discovered == 0:
        blockers.append("no_books_discovered")
    for book_id, book in per_book.items():
        if not book["sentence_ids_unique"]:
            blockers.append(f"duplicate_sentence_ids:{book_id}")
        if not book["paragraph_ids_unique"]:
            blockers.append(f"duplicate_paragraph_ids:{book_id}")
        if book["failed_joins"]:
            blockers.append(f"orphan_sentence_ids:{book_id}")
        if book["corrupt_artifacts"]:
            blockers.append(f"corrupt_artifacts:{book_id}")
    if database.get("present") and not database.get("available") and database.get("error"):
        blockers.append("catalog_open_failed")
    return len(blockers) == 0, blockers


def _readiness_model(
    per_book: dict[str, dict[str, Any]],
    database: dict[str, Any],
    corpus: dict[str, Any],
    n_books_discovered: int,
    *,
    hard_blockers: list[str],
) -> dict[str, Any]:
    """Multi-scope readiness: ready / ready_with_caveats / not_ready.

    ``trust_ready`` remains True only when overall readiness is ``ready``
    (no hard blockers and no material caveats). Caveated corpora are
    analytically useful but must not claim absolute release trust.
    """
    scopes: dict[str, dict[str, Any]] = {
        "source_integrity": {"status": "ready", "caveats": []},
        "text_integrity": {"status": "ready", "caveats": []},
        "structure": {"status": "ready", "caveats": []},
        "sentence_segmentation": {"status": "ready", "caveats": []},
        "language_support": {"status": "ready", "caveats": []},
        "core_measurements": {"status": "ready", "caveats": []},
        "semantic_models": {"status": "ready", "caveats": []},
        "book_report": {"status": "ready", "caveats": []},
        "corpus_comparison": {"status": "ready", "caveats": []},
    }
    caveats: list[dict[str, Any]] = []

    def _caveat(scope: str, code: str, detail: str, *, severity: str = "caveat") -> None:
        entry = {"scope": scope, "code": code, "detail": detail, "severity": severity}
        caveats.append(entry)
        scopes[scope]["caveats"].append(entry)
        if severity == "blocker":
            scopes[scope]["status"] = "not_ready"
        elif scopes[scope]["status"] == "ready":
            scopes[scope]["status"] = "ready_with_caveats"

    if n_books_discovered == 0:
        _caveat("source_integrity", "no_books_discovered", "No books discovered", severity="blocker")

    for book_id, book in per_book.items():
        if book.get("corrupt_artifacts"):
            _caveat(
                "source_integrity",
                "corrupt_artifacts",
                f"{book_id}: {book['corrupt_artifacts'][:3]}",
                severity="blocker",
            )
        if not book.get("sentence_ids_unique") or not book.get("paragraph_ids_unique"):
            _caveat(
                "text_integrity",
                "duplicate_ids",
                book_id,
                severity="blocker",
            )
        if book.get("failed_joins"):
            _caveat(
                "text_integrity",
                "orphan_sentence_ids",
                book_id,
                severity="blocker",
            )
        st = (book.get("structure") or {}).get("structure_status")
        if st in {"failed_structure", "failed"}:
            _caveat(
                "structure",
                "structure_failed",
                f"{book_id}: {st}",
                severity="caveat",
            )
        elif st in {"degraded", "unavailable"}:
            _caveat(
                "structure",
                "structure_degraded",
                f"{book_id}: {st}",
                severity="caveat",
            )
        topo = (book.get("structure") or {}).get("topology") or {}
        unmatched = topo.get("unmatched_strong_nav_headings") or []
        expected_n = int(topo.get("expected_strong_heading_count") or 0)
        if expected_n >= 3 and unmatched and len(unmatched) / expected_n >= 0.4:
            _caveat(
                "structure",
                "topology_nav_mismatch",
                f"{book_id}: unmatched={unmatched[:5]}",
                severity="caveat",
            )
        for stem in book.get("unavailable_analyses") or []:
            if stem in {"sentiment", "emotions", "pos", "entities", "readability"}:
                _caveat(
                    "language_support",
                    "analysis_unavailable",
                    f"{book_id}/{stem}",
                    severity="caveat",
                )
        for stem in book.get("failed_analyses") or []:
            _caveat(
                "core_measurements",
                "analysis_failed",
                f"{book_id}/{stem}",
                severity="caveat",
            )
        emb = book.get("embeddings") or {}
        for level, entry in emb.items():
            if entry.get("available") and not entry.get("aligned", True):
                _caveat(
                    "semantic_models",
                    "embedding_misaligned",
                    f"{book_id}/{level}",
                    severity="blocker",
                )
        if not book.get("report_present"):
            _caveat(
                "book_report",
                "report_missing",
                book_id,
                severity="caveat",
            )

    if database.get("present") and not database.get("available") and database.get("error"):
        _caveat(
            "corpus_comparison",
            "catalog_open_failed",
            str(database.get("error")),
            severity="blocker",
        )
    for axis, info in (corpus.get("axes") or {}).items():
        if info.get("error"):
            _caveat(
                "corpus_comparison",
                "axis_error",
                f"{axis}: {info['error']}",
                severity="caveat",
            )

    if hard_blockers or any(s["status"] == "not_ready" for s in scopes.values()):
        overall = "not_ready"
    elif caveats:
        overall = "ready_with_caveats"
    else:
        overall = "ready"

    return {
        "overall": overall,
        "scopes": scopes,
        "caveats": caveats,
        "definition": (
            "ready: no known blocker makes the resulting analysis materially "
            "misleading as a whole. ready_with_caveats: core integrity holds "
            "but one or more scopes (structure, language support, reports, …) "
            "have machine-readable limitations. not_ready: hard integrity "
            "failure (duplicate IDs, corrupt artifacts, empty corpus, …)."
        ),
    }


def build_validation_summary(output_dir: Path | str | OutputLayout) -> dict[str, Any]:
    """Inspect ``output_dir`` and return a machine-readable validation summary.

    Never recomputes analyses; only reads artifacts already on disk. Safe to
    call on a partially-complete or even empty outputs directory.
    """
    layout = _layout_for(output_dir)
    n_discovered, discovered_ids = checks.discovered_book_count(layout)
    book_ids = checks.list_book_ids(layout)

    per_book: dict[str, dict[str, Any]] = {}
    for book_id in book_ids:
        try:
            per_book[book_id] = _per_book_summary(layout, book_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Validation failed for book %s: %s", book_id, exc)
            per_book[book_id] = {
                "structure": {"available": False},
                "source_coverage_warnings": [],
                "duplicated_text_warning_count": 0,
                "excluded_text_fraction": None,
                "n_sentences_total": 0,
                "n_sentences_analyzed": 0,
                "n_paragraphs_total": 0,
                "sentence_ids_unique": True,
                "paragraph_ids_unique": True,
                "duplicate_sentence_id_examples": [],
                "duplicate_paragraph_id_examples": [],
                "orphan_sentence_ids": {},
                "failed_joins": 0,
                "analysis_row_counts": {},
                "embeddings": {},
                "report_present": False,
                "written_report_present": False,
                "unavailable_analyses": [],
                "partial_analyses": [],
                "failed_analyses": [],
                "missing_artifacts": [],
                "corrupt_artifacts": [f"validation error for {book_id}: {exc}"],
                "stale_cache_hint": None,
            }

    books_extracted = sum(
        1
        for b in per_book.values()
        if b["n_sentences_total"] > 0 or b["structure"].get("available")
    )
    books_with_reports = sum(1 for b in per_book.values() if b["report_present"])

    run_section = _run_summary_section(layout)
    database_section = _database_section(layout)
    corpus_section = _corpus_section(layout)
    issues = _collect_issues(per_book, corpus_section)
    trust_ready_integrity, trust_blockers = _trust_gate(
        per_book, database_section, n_discovered
    )
    readiness = _readiness_model(
        per_book,
        database_section,
        corpus_section,
        n_discovered,
        hard_blockers=trust_blockers,
    )
    # Absolute boolean: only fully ready corpora (no caveats) are trust_ready.
    trust_ready = trust_ready_integrity and readiness["overall"] == "ready"

    try:
        from book_analyzer.validation.sanity import run_corpus_sanity

        sanity = run_corpus_sanity(layout)
        if sanity.get("anomalies"):
            for anom in sanity["anomalies"][:50]:
                issues.setdefault("corpus_inconsistencies", []).append(
                    f"sanity:{anom.get('code')}:{anom.get('book_id')}:{anom.get('detail')}"
                )
            readiness["caveats"].append(
                {
                    "scope": "core_measurements",
                    "code": "sanity_anomalies",
                    "detail": f"{sanity.get('n_anomalies')} anomaly(ies)",
                    "severity": "caveat",
                }
            )
            if readiness["overall"] == "ready":
                readiness["overall"] = "ready_with_caveats"
            trust_ready = trust_ready_integrity and readiness["overall"] == "ready"
    except Exception as exc:  # noqa: BLE001
        logger.warning("Corpus sanity checks failed: %s", exc)
        sanity = {"ok": False, "error": str(exc)}

    major_warnings: list[str] = []
    if issues["invalid_ids_or_joins"]:
        major_warnings.append(
            f"{len(issues['invalid_ids_or_joins'])} join/ID integrity issue(s) across the corpus"
        )
    if issues["corrupt_artifacts"]:
        major_warnings.append(f"{len(issues['corrupt_artifacts'])} corrupt artifact(s) detected")
    if issues["missing_artifacts"]:
        major_warnings.append(f"{len(issues['missing_artifacts'])} expected artifact(s) missing")
    if run_section.get("n_failures"):
        major_warnings.append(f"last run recorded {run_section['n_failures']} stage failure(s)")
    if readiness["overall"] != "ready":
        major_warnings.append(
            f"readiness={readiness['overall']}: "
            + ", ".join(trust_blockers or [c["code"] for c in readiness["caveats"][:8]])
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "output_dir": str(layout.root),
        "books_discovered": n_discovered,
        "books_extracted": books_extracted,
        "books_with_reports": books_with_reports,
        "book_ids": book_ids,
        "per_book": per_book,
        "aggregate": _aggregate(per_book),
        "run": run_section,
        "database": database_section,
        "corpus": corpus_section,
        "issues": issues,
        "major_warnings": major_warnings,
        "trust_ready": trust_ready,
        "trust_blockers": trust_blockers,
        "readiness": readiness,
        "sanity": sanity,
    }


def write_validation_summary(output_dir: Path | str | OutputLayout) -> dict[str, Any]:
    """Build the validation summary and write it to ``outputs/validation_summary.json``.

    Returns the summary dict (also written to disk) so callers (pipeline hook,
    CLI) share one code path.
    """
    layout = _layout_for(output_dir)
    summary = build_validation_summary(layout)
    ensure_layout(layout.root)
    write_json(layout.root / "validation_summary.json", summary)
    return summary


def read_validation_summary(output_dir: Path | str | OutputLayout) -> dict[str, Any] | None:
    """Read a previously-written ``validation_summary.json``, if present."""
    layout = _layout_for(output_dir)
    return read_json(layout.root / "validation_summary.json", default=None)
