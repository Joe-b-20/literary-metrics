"""Unit tests for the validation package on a tiny fake output tree.

These tests never invoke the real pipeline — they hand-build a minimal
``outputs/`` directory (parquet/JSON files) covering both a healthy book and
a deliberately broken one, then assert that
:func:`book_analyzer.validation.summary.build_validation_summary` reports the
breakage precisely and leaves the healthy book alone.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from book_analyzer.persistence.paths import OutputLayout, ensure_book_layout, ensure_layout
from book_analyzer.validation.checks import (
    check_embeddings_alignment,
    check_id_uniqueness,
    check_orphan_ids,
)
from book_analyzer.validation.summary import build_validation_summary, write_validation_summary


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def _write_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def _make_healthy_book(layout: OutputLayout, book_id: str) -> None:
    ensure_book_layout(layout, book_id)
    sentence_ids = [f"{book_id}__s_{i:03d}" for i in range(5)]
    paragraph_ids = [f"{book_id}__p_{i:03d}" for i in range(3)]

    sentences = pd.DataFrame(
        {
            "sentence_id": sentence_ids,
            "paragraph_id": [paragraph_ids[i % 3] for i in range(5)],
            "chapter_id": ["ch1"] * 5,
            "text": [f"Sentence {i}." for i in range(5)],
            "included_in_analysis": [True] * 5,
        }
    )
    paragraphs = pd.DataFrame({"paragraph_id": paragraph_ids, "included_in_analysis": [True] * 3})
    _write_parquet(layout.book_text_dir(book_id) / "sentences.parquet", sentences)
    _write_parquet(layout.book_text_dir(book_id) / "paragraphs.parquet", paragraphs)
    (layout.book_text_dir(book_id) / "preserved_book.txt").write_text("Some preserved text." * 10, encoding="utf-8")

    mechanical = pd.DataFrame({"sentence_id": sentence_ids, "n_words": [3, 4, 5, 3, 2]})
    _write_parquet(layout.book_analysis_dir(book_id) / "mechanical.parquet", mechanical)

    _write_json(
        layout.book_quality_dir(book_id) / "extraction_report.json",
        {
            "overall_confidence": "high",
            "structure_status": "ok",
            "structure_gate": {
                "chapter_sentence_coverage_ratio": 0.95,
                "chapter_vs_sentence_char_ratio": 0.9,
                "null_chapter_id_fraction": 0.0,
            },
            "n_excluded": 1,
            "n_paragraphs_preserved": 3,
            "checks": {"duplicates": [], "possible_missing_content": []},
        },
    )
    _write_json(layout.book_metadata_dir(book_id) / "book_metadata.json", {"book_id": book_id, "title": "Healthy"})

    n = len(sentence_ids)
    emb = np.random.rand(n, 8).astype(np.float32)
    np.save(layout.book_embeddings_dir(book_id) / "sentence_embeddings.npy", emb)
    _write_json(
        layout.book_embeddings_dir(book_id) / "sentence_embeddings_meta.json",
        {"available": True, "n": n, "dim": 8, "level": "sentence"},
    )
    _write_parquet(
        layout.book_embeddings_dir(book_id) / "embedding_index.parquet",
        pd.DataFrame({"row": range(n), "id": sentence_ids, "level": ["sentence"] * n}),
    )

    report_dir = layout.book_report_dir(book_id)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "index.html").write_text("<html>report</html>", encoding="utf-8")
    (report_dir / "written_report.md").write_text("# Report", encoding="utf-8")


def _make_broken_book(layout: OutputLayout, book_id: str) -> None:
    ensure_book_layout(layout, book_id)
    # Duplicate sentence_id + an orphan reference in the analysis table.
    sentence_ids = [f"{book_id}__s_000", f"{book_id}__s_000", f"{book_id}__s_001"]
    sentences = pd.DataFrame(
        {
            "sentence_id": sentence_ids,
            "paragraph_id": [f"{book_id}__p_000"] * 3,
            "chapter_id": ["ch1"] * 3,
            "text": ["Dup one.", "Dup two.", "Real."],
            "included_in_analysis": [True] * 3,
        }
    )
    _write_parquet(layout.book_text_dir(book_id) / "sentences.parquet", sentences)
    # No preserved_book.txt written at all — missing artifact.

    mechanical = pd.DataFrame(
        {
            "sentence_id": [f"{book_id}__s_000", f"{book_id}__s_999_NOPE"],
            "n_words": [3, 4],
        }
    )
    _write_parquet(layout.book_analysis_dir(book_id) / "mechanical.parquet", mechanical)

    _write_json(
        layout.book_quality_dir(book_id) / "extraction_report.json",
        {
            "overall_confidence": "low",
            "structure_status": "degraded",
            "structure_gate": {
                "chapter_sentence_coverage_ratio": 0.1,
                "chapter_vs_sentence_char_ratio": 0.2,
                "null_chapter_id_fraction": 0.5,
            },
            "checks": {
                "duplicates": [{"content_hash": "x", "count": 2, "paragraph_ids": ["a", "b"]}],
                "possible_missing_content": ["gap detected"],
            },
        },
    )

    # Embeddings misaligned: meta claims 3, but only 2 rows actually saved.
    emb = np.random.rand(2, 8).astype(np.float32)
    np.save(layout.book_embeddings_dir(book_id) / "sentence_embeddings.npy", emb)
    _write_json(
        layout.book_embeddings_dir(book_id) / "sentence_embeddings_meta.json",
        {"available": True, "n": 3, "dim": 8, "level": "sentence"},
    )
    # No report written — report_present should be False.


@pytest.fixture
def fake_outputs(tmp_path: Path) -> OutputLayout:
    layout = ensure_layout(tmp_path / "outputs")
    _make_healthy_book(layout, "healthy_book")
    _make_broken_book(layout, "broken_book")
    return layout


def test_books_discovered_extracted_and_reports(fake_outputs: OutputLayout) -> None:
    summary = build_validation_summary(fake_outputs.root)
    assert summary["books_discovered"] == 2
    assert set(summary["book_ids"]) == {"healthy_book", "broken_book"}
    assert summary["books_extracted"] == 2
    # Only the healthy book wrote a report.
    assert summary["books_with_reports"] == 1


def test_healthy_book_has_no_issues(fake_outputs: OutputLayout) -> None:
    summary = build_validation_summary(fake_outputs.root)
    healthy = summary["per_book"]["healthy_book"]
    assert healthy["sentence_ids_unique"] is True
    assert healthy["failed_joins"] == 0
    assert healthy["missing_artifacts"] == []
    assert healthy["report_present"] is True
    assert healthy["embeddings"]["sentence"]["aligned"] is True


def test_broken_book_duplicate_sentence_ids_detected(fake_outputs: OutputLayout) -> None:
    summary = build_validation_summary(fake_outputs.root)
    broken = summary["per_book"]["broken_book"]
    assert broken["sentence_ids_unique"] is False
    assert "broken_book__s_000" in broken["duplicate_sentence_id_examples"]


def test_broken_book_orphan_sentence_id_detected(fake_outputs: OutputLayout) -> None:
    summary = build_validation_summary(fake_outputs.root)
    broken = summary["per_book"]["broken_book"]
    orphan = broken["orphan_sentence_ids"]["mechanical"]
    assert orphan["checked"] is True
    assert orphan["n_orphans"] == 1
    assert "broken_book__s_999_NOPE" in orphan["examples"]
    assert broken["failed_joins"] == 1


def test_broken_book_missing_artifacts_and_report(fake_outputs: OutputLayout) -> None:
    summary = build_validation_summary(fake_outputs.root)
    broken = summary["per_book"]["broken_book"]
    assert any("preserved_book.txt" in p for p in broken["missing_artifacts"])
    assert broken["report_present"] is False


def test_broken_book_embeddings_misalignment_detected(fake_outputs: OutputLayout) -> None:
    summary = build_validation_summary(fake_outputs.root)
    broken = summary["per_book"]["broken_book"]
    sentence_level = broken["embeddings"]["sentence"]
    assert sentence_level["aligned"] is False
    assert sentence_level["n_meta"] == 3
    assert sentence_level["n_npy"] == 2


def test_source_coverage_and_duplicate_text_warnings(fake_outputs: OutputLayout) -> None:
    summary = build_validation_summary(fake_outputs.root)
    broken = summary["per_book"]["broken_book"]
    assert broken["duplicated_text_warning_count"] == 1
    assert any("possible_missing_content" in w for w in broken["source_coverage_warnings"])
    assert any("low chapter_sentence_coverage_ratio" in w for w in broken["source_coverage_warnings"])


def test_trust_gate_flags_broken_corpus(fake_outputs: OutputLayout) -> None:
    summary = build_validation_summary(fake_outputs.root)
    assert summary["trust_ready"] is False
    joined_blockers = " ".join(summary["trust_blockers"])
    assert "duplicate_sentence_ids:broken_book" in joined_blockers
    assert "orphan_sentence_ids:broken_book" in joined_blockers
    # The healthy book must never show up in the trust blockers.
    assert "healthy_book" not in joined_blockers


def test_issues_are_grouped_by_category(fake_outputs: OutputLayout) -> None:
    summary = build_validation_summary(fake_outputs.root)
    issues = summary["issues"]
    assert any("broken_book" in e for e in issues["missing_artifacts"])
    assert any("broken_book" in e for e in issues["invalid_ids_or_joins"])
    assert any("broken_book" in e for e in issues["missing_embeddings"])
    assert any("broken_book" in e for e in issues["suspicious_extraction"])
    assert any("broken_book" in e for e in issues["report_problems"])
    # Healthy book should not contribute to any issue category.
    for category_entries in issues.values():
        assert not any("healthy_book" in e for e in category_entries)


def test_clean_only_corpus_is_trust_ready(tmp_path: Path) -> None:
    layout = ensure_layout(tmp_path / "outputs")
    _make_healthy_book(layout, "healthy_book")
    summary = build_validation_summary(layout.root)
    assert summary["trust_ready"] is True
    assert summary["trust_blockers"] == []
    assert summary["major_warnings"] == []


def test_write_validation_summary_persists_to_disk(fake_outputs: OutputLayout) -> None:
    summary = write_validation_summary(fake_outputs.root)
    written_path = fake_outputs.root / "validation_summary.json"
    assert written_path.exists()
    on_disk = json.loads(written_path.read_text(encoding="utf-8"))
    assert on_disk["books_discovered"] == summary["books_discovered"]
    assert on_disk["trust_ready"] == summary["trust_ready"]


def test_no_books_is_not_trust_ready(tmp_path: Path) -> None:
    layout = ensure_layout(tmp_path / "outputs")
    summary = build_validation_summary(layout.root)
    assert summary["books_discovered"] == 0
    assert summary["trust_ready"] is False
    assert "no_books_discovered" in summary["trust_blockers"]


def test_missing_output_dir_does_not_raise(tmp_path: Path) -> None:
    summary = build_validation_summary(tmp_path / "does_not_exist_yet")
    assert summary["books_discovered"] == 0
    assert summary["trust_ready"] is False


def test_corpus_similarity_axis_off_diagonal_fraction(tmp_path: Path) -> None:
    layout = ensure_layout(tmp_path / "outputs")
    ids = ["b1", "b2", "b3"]
    mat = np.array(
        [
            [1.0, 0.8, float("nan")],
            [0.8, 1.0, 0.5],
            [float("nan"), 0.5, 1.0],
        ]
    )
    frame = pd.DataFrame(mat, index=ids, columns=ids)
    sim_dir = layout.corpus_dir / "similarity_matrices"
    _write_parquet(sim_dir / "semantic.parquet", frame)

    summary = build_validation_summary(layout.root)
    axis = summary["corpus"]["axes"]["semantic"]
    assert axis["n_books"] == 3
    # 6 off-diagonal cells total, 2 are NaN -> 4/6 populated.
    assert axis["off_diagonal_non_nan_fraction"] == pytest.approx(4 / 6)


# --------------------------------------------------------------------- checks


def test_check_id_uniqueness_on_none_frame() -> None:
    result = check_id_uniqueness(None, "sentence_id")
    assert result["available"] is False
    assert result["unique"] is True


def test_check_orphan_ids_with_no_id_column() -> None:
    frame = pd.DataFrame({"value": [1, 2, 3]})
    result = check_orphan_ids(frame, {"a", "b"})
    assert result["checked"] is False
    assert result["n_orphans"] == 0


def test_check_embeddings_alignment_missing_level(tmp_path: Path) -> None:
    result = check_embeddings_alignment(tmp_path)
    assert result == {}


def test_catalog_duckdb_check_reads_tables(tmp_path: Path) -> None:
    duckdb = pytest.importorskip("duckdb")
    from book_analyzer.validation.checks import check_catalog_duckdb

    db_path = tmp_path / "catalog.duckdb"
    con = duckdb.connect(str(db_path))
    con.execute("CREATE TABLE books (book_id VARCHAR)")
    con.execute("INSERT INTO books VALUES ('a'), ('b')")
    con.close()

    result = check_catalog_duckdb(db_path)
    assert result["present"] is True
    assert result["available"] is True
    assert result["tables"]["books"] == 2


def test_catalog_duckdb_check_missing_file(tmp_path: Path) -> None:
    from book_analyzer.validation.checks import check_catalog_duckdb

    result = check_catalog_duckdb(tmp_path / "no_such.duckdb")
    assert result["present"] is False
    assert result["available"] is False
