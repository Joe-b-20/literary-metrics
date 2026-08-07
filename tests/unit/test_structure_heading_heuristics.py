"""Heading / title heuristics that previously false-promoted prose to chapters."""

from __future__ import annotations

from book_analyzer.epub.html_extract import ExtractedBlock
from book_analyzer.epub.structure import (
    _is_chapter_heading,
    _kind_from_title,
    _label_looks_like_chapter,
    _looks_like_numbered_section,
    _sanitize_section_title,
)
from book_analyzer.models.text_units import StructuralKind
from book_analyzer.reporting.written import _looks_like_junk_evidence


def test_prose_starting_with_did_dill_child_not_headings() -> None:
    false_positives = [
        "Dill was from Meridian, Mississippi, was spending the summer with his aunt.",
        "Did you kill him?",
        "Did you have any friends?",
        "Child of God",
        "I mentioned that the weather was cold.",
    ]
    for text in false_positives:
        assert not _looks_like_numbered_section(text), text
        assert not _label_looks_like_chapter(text), text
        assert not _is_chapter_heading(ExtractedBlock(text=text, kind="paragraph")), text
        # Long prose must not survive as a chapter title.
        if len(text) > 60:
            assert _sanitize_section_title(text) is None, text


def test_real_numbered_and_roman_titles_still_match() -> None:
    # Arabic / roman / word-number forms go through _looks_like_numbered_section.
    numbered = [
        "1 THE TEXAN",
        "IV - How Candide found his old Master Pangloss again",
        "124 WAS SPITEFUL",
        "I",
        "II",
        "III",
        "12",
        "One",
    ]
    for text in numbered:
        assert _looks_like_numbered_section(text), text
        assert _label_looks_like_chapter(text), text
        assert _kind_from_title(text) in {
            StructuralKind.CHAPTER,
            StructuralKind.PART,
        }, text

    # Explicit "Chapter N" / "Ch. N" forms are recognized via the chapter-heading
    # path (_CHAPTER_HEADING_RE → _label_looks_like_chapter / _is_chapter_heading).
    chapter_words = ["Chapter 1", "Ch. 3", "Chapter XII", "Ch. 12"]
    for text in chapter_words:
        assert _label_looks_like_chapter(text), text
        assert _is_chapter_heading(ExtractedBlock(text=text, kind="heading")), text
        assert _kind_from_title(text) in {
            StructuralKind.CHAPTER,
            StructuralKind.PART,
        }, text


def test_gutenberg_license_clauses_rejected() -> None:
    junk = [
        "1.C. The Project Gutenberg Literary Archive Foundation (“the Foundation”)",
        "1.E.1. The following sentence, with active links to, or other immediate access",
        "THE FULL PROJECT GUTENBERG LICENSE",
    ]
    for text in junk:
        assert not _looks_like_numbered_section(text), text
        assert _sanitize_section_title(text) is None, text
        assert not _label_looks_like_chapter(text), text
        assert _kind_from_title(text) in {
            StructuralKind.BACK_MATTER,
            StructuralKind.NEUTRAL,
        }, text


def test_contents_with_trailing_punctuation_is_front_matter() -> None:
    assert _kind_from_title("CONTENTS.") == StructuralKind.FRONT_MATTER
    assert _kind_from_title("Contents:") == StructuralKind.FRONT_MATTER


def test_pg_ebook_blurb_is_not_license_only_title() -> None:
    from book_analyzer.epub.structure import _is_gutenberg_license_only_title

    assert not _is_gutenberg_license_only_title(
        "The Project Gutenberg eBook of A Christmas Carol"
    )
    assert not _is_gutenberg_license_only_title(
        "There are several editions of this ebook in the Project Gutenberg collection."
    )
    assert _is_gutenberg_license_only_title("THE FULL PROJECT GUTENBERG LICENSE")
    assert _is_gutenberg_license_only_title(
        "*** END OF THE PROJECT GUTENBERG EBOOK ALICE ***"
    )


def test_sanitize_truncates_prose_after_numbered_title() -> None:
    raw = "124 WAS SPITEFUL. Full of a baby's venom. The women in the house knew it."
    assert _sanitize_section_title(raw) == "124 WAS SPITEFUL"


def test_lowercase_roman_footnote_glyphs_rejected() -> None:
    for text in ("i", "v", "c", "l", "cc", "ci", "cl", "x"):
        assert not _looks_like_numbered_section(text), text
        assert not _label_looks_like_chapter(text), text


def test_allcaps_short_titles_still_match() -> None:
    assert _label_looks_like_chapter("NOT QUITE")
    assert _label_looks_like_chapter("THE ROAD")
    assert _kind_from_title("THE ROAD") == StructuralKind.CHAPTER


def test_junk_evidence_catches_ssi_include() -> None:
    ssi = "<!— #INCLUDE virtual=”include ga-books-texth.html” —>"
    assert _looks_like_junk_evidence(ssi)
    assert _looks_like_junk_evidence('<!-- #INCLUDE virtual="x.html" -->')
    assert not _looks_like_junk_evidence(
        "It was a bright cold day in April, and the clocks were striking thirteen."
    )
