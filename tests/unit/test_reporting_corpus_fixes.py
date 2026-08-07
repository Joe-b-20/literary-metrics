"""Unit tests for reporting/corpus bugfixes (plotly, authors, parquet sanitize)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def test_resolve_include_plotlyjs_modes() -> None:
    from book_analyzer.reporting.figures import resolve_include_plotlyjs

    assert resolve_include_plotlyjs("directory") == "../assets/plotly.min.js"
    assert resolve_include_plotlyjs("local") == "../assets/plotly.min.js"
    assert resolve_include_plotlyjs("embed") is True
    assert resolve_include_plotlyjs("inline") is True
    assert resolve_include_plotlyjs(True) is True
    assert resolve_include_plotlyjs("cdn") == "cdn"
    assert resolve_include_plotlyjs("false") is False
    assert resolve_include_plotlyjs(False) is False
    assert resolve_include_plotlyjs("../assets/plotly.min.js") == "../assets/plotly.min.js"


def test_write_figures_directory_mode_does_not_embed(tmp_path: Path) -> None:
    from book_analyzer.reporting.figures import FigureBundle, FigureResult, write_figures

    fig = {
        "data": [{"type": "scatter", "x": [1, 2], "y": [3, 4]}],
        "layout": {"title": {"text": "t"}},
    }
    bundle = FigureBundle(
        book_id="b1",
        figures=[
            FigureResult(
                id="demo",
                title="Demo",
                signal_kind="static",
                html="",
                figure_json=fig,
                available=True,
            )
        ],
    )
    written = write_figures(bundle, tmp_path, include_plotlyjs="directory")
    html = (tmp_path / "figures" / "demo.html").read_text(encoding="utf-8")
    assert "plotly.min.js" in html
    assert "../assets/plotly.min.js" in html
    # Must not embed the ~4.7MB library
    assert len(html) < 100_000
    assert "plotly_js" in written
    assert (tmp_path / "assets" / "plotly.min.js").exists()


def test_corpus_author_from_authors_list() -> None:
    from book_analyzer.reporting.corpus_html import build_corpus_report_context

    ctx = build_corpus_report_context(
        {
            "books": [
                {
                    "book_id": "orwell",
                    "title": {"normalized": "1984", "original": "1984"},
                    "authors": [{"normalized": "George Orwell", "original": "George Orwell"}],
                    "n_words": 1000,
                }
            ]
        }
    )
    assert ctx["books"][0]["author"] == "George Orwell"
    assert "george orwell" in ctx["books"][0]["search_blob"]


def test_sanitize_empty_struct_for_parquet(tmp_path: Path) -> None:
    from book_analyzer.persistence.io import sanitize_frame_for_parquet, write_parquet

    df = pd.DataFrame(
        [
            {"book_a": "a", "book_b": "b", "score": 0.9, "details": {}},
            {"book_a": "a", "book_b": "c", "score": 0.5, "details": {"axis": "stylistic"}},
        ]
    )
    clean = sanitize_frame_for_parquet(df)
    assert clean.loc[0, "details"] is None
    assert isinstance(clean.loc[1, "details"], str)
    path = tmp_path / "cmp.parquet"
    write_parquet(path, df)
    roundtrip = pd.read_parquet(path)
    assert "details" in roundtrip.columns
    empty = roundtrip.loc[0, "details"]
    assert empty is None or (isinstance(empty, float) and pd.isna(empty))
    assert "stylistic" in str(roundtrip.loc[1, "details"])


def test_catalog_as_number_unwraps_dict() -> None:
    from book_analyzer.corpus.catalog import _as_number, _coerce_float_vector

    assert _as_number({"normalized": "12", "original": "12"}) == 12
    assert _as_number({"nested": 1}) is None
    assert _coerce_float_vector([{"value": 1.5}, {"scaled_sqrt": 2.0}, 3]) == [1.5, 2.0, 3.0]


def test_written_fmt_num_integers_and_junk_filter() -> None:
    from book_analyzer.reporting.written import (
        _fmt_num,
        _looks_like_junk_evidence,
        generate_written_report,
    )

    assert _fmt_num(50045.0, 2) == "50,045"
    assert _fmt_num(112624.00) == "112,624"
    assert _fmt_num(1.234, 3) == "1.234"
    assert _looks_like_junk_evidence("<!-- ISBN:titlepage -->")
    assert _looks_like_junk_evidence("Buy the Book now")
    assert _looks_like_junk_evidence("<!— #INCLUDE virtual=”include ga-books-texth.html” —>")
    assert not _looks_like_junk_evidence("It was a bright cold day in April.")

    report = generate_written_report(
        {
            "book_id": "b1",
            "extraction_quality": {"overall_confidence": "high"},
            "evidence_passages": [
                {"metric": "x", "passage_id": "p1", "text": "Buy the Book"},
                {"metric": "y", "passage_id": "p2", "text": "Real sentence about the plot measurement."},
            ],
        },
        metadata={"title": "T", "authors": [{"normalized": "A"}], "n_words": 100, "n_chars": 500},
        book_profile={"extraction_quality": {"overall_confidence": "low"}},
    )
    identity = next(s for s in report.sections if s.key == "identity")
    assert any("`low`" in b for b in identity.bullets)
    evidence = next(s for s in report.sections if s.key == "evidence")
    assert all("Buy the Book" not in (b or "") for b in evidence.bullets)
    assert any("Real sentence about the plot" in (b or "") for b in evidence.bullets)


def test_dedupe_book_jobs_by_source_hash() -> None:
    from book_analyzer.epub.dedupe import dedupe_book_jobs
    from book_analyzer.pipeline.runner import BookJob

    jobs = [
        BookJob(book_id="a", source_path=Path("a.epub"), source_hash="hash1"),
        BookJob(book_id="b", source_path=Path("b.epub"), source_hash="hash1"),
        BookJob(book_id="c", source_path=Path("c.epub"), source_hash="hash2"),
    ]
    result = dedupe_book_jobs(jobs, skip_duplicates=True)
    assert [j.book_id for j in result.kept] == ["a", "c"]
    assert len(result.duplicates) == 1
    assert result.duplicates[0].duplicate_of == "a"
    assert result.duplicates[0].book_id == "b"


def test_book_index_is_redirect_not_duplicate(tmp_path: Path) -> None:
    from book_analyzer.reporting.corpus_html import write_corpus_html_report

    paths = write_corpus_html_report(
        tmp_path,
        {"books": [{"book_id": "b1", "title": "T", "authors": ["Auth"], "n_words": 10}]},
    )
    index = paths["book_index"].read_text(encoding="utf-8")
    report = paths["corpus_report"].read_text(encoding="utf-8")
    assert index != report
    assert "corpus_report.html" in index
    # Index is a thin redirect/landing page, not a copy of the full report.
    assert len(index) < len(report)
    assert "refresh" in index.lower() or 'href="corpus_report.html"' in index.lower()
