"""Tests for analysis exclusion, TOC stub chapters, and structure quality gate."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from book_analyzer.epub.boilerplate import classify_text, should_exclude_from_analysis
from book_analyzer.epub.extractor import extract_book_or_raise
from book_analyzer.models.text_units import BoilerplateLabel, StructuralKind
from book_analyzer.pipeline.handlers import _sentences_from_parquet, _unit_dicts_from_book
from book_analyzer.reporting.extraction_quality import build_extraction_quality_payload
from tests.fixtures.make_epubs import build_all_fixtures

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "epubs"


@pytest.fixture(scope="module")
def fixtures() -> dict[str, Path]:
    return build_all_fixtures(FIXTURE_DIR)


# ---------------------------------------------------------------------------
# A. Boilerplate classification + analysis exclusion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected_label",
    [
        ("ISBN:titlepage_image,open_to_titlepage", BoilerplateLabel.TITLE_PAGE),
        ("Buy the Book", BoilerplateLabel.PUBLISHER_AD),
        ("About the Author", BoilerplateLabel.PUBLISHER_AD),
        ("Also by Toni Morrison", BoilerplateLabel.PUBLISHER_AD),
        (
            "This eBook is for the use of anyone anywhere in the United States "
            "and most other parts of the world at no cost. Project Gutenberg.",
            BoilerplateLabel.COPYRIGHT,
        ),
        ("Copyright © 1945 by Eric Blair. All rights reserved.", BoilerplateLabel.COPYRIGHT),
        (
            '<!— #INCLUDE virtual=”include ga-books-texth.html” —>',
            BoilerplateLabel.PUBLISHER_AD,
        ),
    ],
)
def test_classify_junk_patterns_exclude(text: str, expected_label: BoilerplateLabel) -> None:
    result = classify_text(text)
    assert result.label == expected_label
    assert result.include_in_analysis is False
    assert should_exclude_from_analysis(result.label)


def test_toc_stubs_boilerplate_excludes_junk(fixtures: dict[str, Path]) -> None:
    result = extract_book_or_raise(fixtures["toc_stubs_boilerplate"])
    book = result.book

    junk_markers = (
        "ISBN:titlepage",
        "Buy the Book",
        "About the Author",
        "Also by Toni Morrison",
    )
    for marker in junk_markers:
        hits = [p for p in book.paragraphs if marker.lower() in p.text_preserved.lower()]
        assert hits, f"expected preserved paragraph containing {marker!r}"
        assert all(not p.included_in_analysis for p in hits), marker

    analysis_texts = " ".join(
        p.text_preserved for p in book.paragraphs if p.included_in_analysis
    ).lower()
    for marker in junk_markers:
        assert marker.lower() not in analysis_texts

    # Real chapter prose remains in analysis.
    assert any(
        "hen-houses" in p.text_preserved and p.included_in_analysis for p in book.paragraphs
    )


def test_unit_dicts_and_loader_filter_junk(fixtures: dict[str, Path], tmp_path: Path) -> None:
    result = extract_book_or_raise(fixtures["toc_stubs_boilerplate"])
    sentences, paragraphs, _chapters = _unit_dicts_from_book(result.book)

    assert any(not s["included_in_analysis"] for s in sentences)
    assert any(s["included_in_analysis"] for s in sentences)

    # Persist like handle_extract, then ensure analysis loader drops junk.
    text_dir = tmp_path / "text"
    text_dir.mkdir()
    pd.DataFrame(sentences).to_parquet(text_dir / "sentences.parquet")
    loaded = _sentences_from_parquet(text_dir)
    assert loaded
    assert all(s.get("included_in_analysis", True) for s in loaded)
    blob = " ".join(s["text"] for s in loaded).lower()
    assert "isbn:titlepage" not in blob
    assert "buy the book" not in blob
    assert "hen-houses" in blob


# ---------------------------------------------------------------------------
# B/C. TOC stubs + nav-titled chapter linkage + quality gate
# ---------------------------------------------------------------------------


def test_toc_stubs_do_not_become_empty_chapters(fixtures: dict[str, Path]) -> None:
    result = extract_book_or_raise(fixtures["toc_stubs_boilerplate"])
    book = result.book

    # TOC listing must not produce title-only analysis chapters.
    emptyish = [
        ch
        for ch in book.chapters
        if len((ch.text_preserved or "").strip()) < 50
    ]
    assert emptyish == []

    assert len(book.chapters) == 3
    titles = {ch.title for ch in book.chapters}
    assert titles == {"Chapter 1", "Chapter 2", "Chapter 3"}

    analysis_sents = [s for s in book.sentences if s.included_in_analysis]
    null_frac = sum(1 for s in analysis_sents if not s.chapter_id) / max(len(analysis_sents), 1)
    assert null_frac < 0.2

    # No chapter named after publisher ads.
    assert not any(
        ch.title and "buy the book" in ch.title.lower() for ch in book.chapters
    )
    assert not any(
        ch.title and "about the author" in (ch.title or "").lower() for ch in book.chapters
    )


def test_nav_titled_chapters_get_chapter_ids(fixtures: dict[str, Path]) -> None:
    result = extract_book_or_raise(fixtures["nav_titled_chapters"])
    book = result.book
    assert len(book.chapters) == 3
    titles = {ch.title for ch in book.chapters}
    assert "1 THE TEXAN" in titles
    assert "2 CLEVINGER" in titles
    assert "Chapter 1919" in titles
    analysis_sents = [s for s in book.sentences if s.included_in_analysis]
    assert analysis_sents
    null_frac = sum(1 for s in analysis_sents if not s.chapter_id) / len(analysis_sents)
    assert null_frac < 0.2
    gate = book.extraction_quality.get("structure_gate") or {}
    assert book.extraction_quality.get("structure_status") in {"ok", "degraded"}
    assert gate.get("structure_status") != "failed_structure"


def test_structure_gate_fails_on_broken_linkage() -> None:
    """Synthetic quality payload: gate must force overall_confidence=low."""
    payload = build_extraction_quality_payload(
        {
            "success": True,
            "spine": [{"href": "a.xhtml"}],
            "reconstructed_sections": [{"section_id": "s1"}],
            "chapter_boundaries": [],
            "warnings": [],
            "n_chapters": 10,
            "n_sentences": 100,
            "structure_status": "failed_structure",
            "structure_gate": {
                "structure_status": "failed_structure",
                "structure_failure_reasons": ["high_null_chapter_id_fraction"],
                "null_chapter_id_fraction": 0.99,
            },
            "overall_confidence": "high",  # would be wrong; gate must override
            "validation": {"ok": True},
        },
        book_id="fake",
    )
    assert payload["overall_confidence"] == "low"
    assert payload["structure_status"] == "failed_structure"


def test_normal_chapters_structure_ok(fixtures: dict[str, Path]) -> None:
    result = extract_book_or_raise(fixtures["normal_chapters"])
    quality = result.book.extraction_quality
    assert quality.get("structure_status") in {"ok", "degraded"}
    assert quality.get("overall_confidence") in {"high", "medium"}
    assert len(result.book.chapters) >= 2
    assert all(s.kind != StructuralKind.FRONT_MATTER or not s.chapter_id for s in result.book.sections)


def test_no_chapters_structure_unavailable_not_high(fixtures: dict[str, Path]) -> None:
    result = extract_book_or_raise(fixtures["no_chapters"])
    quality = result.book.extraction_quality
    # Continuous prose with no chapter evidence: structure unavailable, not high confidence.
    assert quality.get("structure_status") == "unavailable"
    assert quality.get("overall_confidence") != "high"
    assert result.book.chapters == []


def test_gutenberg_license_tail_does_not_eat_last_chapter(fixtures: dict[str, Path]) -> None:
    result = extract_book_or_raise(fixtures["chapter_with_gutenberg_license"])
    titles = [(c.title or "").strip() for c in result.book.chapters if c.included_in_analysis]
    assert any(t.startswith("Chapter 2") for t in titles), titles
    matter = [
        s
        for s in result.book.sections
        if s.kind == StructuralKind.BACK_MATTER
    ]
    assert matter, "license should be retained as back matter"
    assert all(not s.included_in_analysis for s in matter)
    # Literary body must not sit inside back matter.
    for s in matter:
        text = (s.text_preserved or "").lower()
        assert "road had turned to dust" not in text
        assert "project gutenberg" in text or "license" in (s.title or "").lower()


def test_contents_nav_on_body_keeps_literary_text(fixtures: dict[str, Path]) -> None:
    result = extract_book_or_raise(fixtures["contents_nav_on_body"])
    # Must not dump the whole first file as front-matter TOC.
    huge_toc = [
        s
        for s in result.book.sections
        if s.kind == StructuralKind.FRONT_MATTER
        and s.boundary_reason == "toc_document_not_split"
        and len(s.text_preserved or "") > 500
    ]
    assert not huge_toc
    included = "\n".join(
        p.text_preserved or ""
        for s in result.book.sections
        for p in s.paragraphs
        if p.included_in_analysis
    )
    assert "Marley was dead" in included
    assert all(
        not s.included_in_analysis
        for s in result.book.sections
        if s.kind in {StructuralKind.FRONT_MATTER, StructuralKind.BACK_MATTER}
    )
