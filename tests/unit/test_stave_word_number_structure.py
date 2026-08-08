"""Regression: word-number stave labels + illustration/subtitle anchors.

Reproduces the Christmas Carol failure mode with synthetic prose only:
nav lists STAVE ONE..FIVE (word numbers) interleaved with ALL-CAPS subtitles
and illustration captions. Reconstruction must recover exactly five staves
and must not promote author initials ("C. D.") or captions to chapters.
"""

from __future__ import annotations

from pathlib import Path

from book_analyzer.epub.extractor import extract_book
from book_analyzer.epub.structure import (
    _CHAPTER_HEADING_RE,
    _is_chapter_heading,
    _kind_from_title,
    _looks_like_numbered_section,
)
from book_analyzer.epub.html_extract import ExtractedBlock
from book_analyzer.models.text_units import StructuralKind

FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "epubs"
    / "stave_word_numbers_with_illustrations.epub"
)


def test_stave_word_numbers_are_strong_chapter_headings() -> None:
    for title in ("STAVE ONE.", "STAVE TWO.", "Stave Three", "Book Two", "Part Three"):
        assert _CHAPTER_HEADING_RE.match(title), title
        assert _is_chapter_heading(ExtractedBlock(text=title, kind="heading", heading_level=2))
        assert _kind_from_title(title) in {StructuralKind.CHAPTER, StructuralKind.PART}


def test_author_initials_are_not_numbered_sections() -> None:
    for title in ("C. D.", "J. R. R.", "I. A."):
        assert not _looks_like_numbered_section(title), title
        assert not _is_chapter_heading(ExtractedBlock(text=title, kind="heading", heading_level=2))


def test_synthetic_stave_epub_recovers_five_staves() -> None:
    assert FIXTURE.exists(), FIXTURE
    result = extract_book(FIXTURE)
    book = result.book
    titles = [(c.title or "").strip() for c in book.chapters]
    assert len(book.chapters) == 5, titles
    assert titles == [
        "STAVE ONE.",
        "STAVE TWO.",
        "STAVE THREE.",
        "STAVE FOUR.",
        "STAVE FIVE.",
    ]
    # No illustration/subtitle false chapters.
    joined = " ".join(titles).upper()
    assert "OPENING SCENE" not in joined
    assert "LANTERN" not in joined
    assert "C. D." not in titles

    gate = (book.extraction_quality or {}).get("structure_gate") or {}
    assert gate.get("structure_status") == "ok"
    topo = gate.get("topology") or {}
    assert topo.get("expected_strong_heading_count", 0) >= 5
    assert topo.get("reconstructed_strong_heading_count") == 5
    assert topo.get("numbering_monotonic") is True

    # Sentence → stave linkage: nearly all analysis sentences carry a chapter_id.
    analysis = [s for s in book.sentences if s.included_in_analysis]
    linked = [s for s in analysis if s.chapter_id]
    assert analysis
    assert len(linked) / len(analysis) >= 0.95

    # No duplicated literary body across chapters.
    bodies = [(c.text_preserved or "").strip() for c in book.chapters]
    assert all(bodies)
    assert len(set(bodies)) == len(bodies)
    for marker, body in zip(
        ("Alpha", "Beta", "Gamma", "Delta", "Epsilon"),
        bodies,
    ):
        assert marker in body
