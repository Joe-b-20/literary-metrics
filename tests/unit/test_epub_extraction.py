"""Unit tests for EPUB extraction: reading order, integrity, IDs, paragraphs."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from book_analyzer.epub.discovery import discover_epubs
from book_analyzer.epub.extractor import ExtractorConfig, extract_book, extract_book_or_raise
from book_analyzer.epub.html_extract import extract_xhtml_text
from book_analyzer.epub.parser import parse_epub
from book_analyzer.epub.validator import validate_epub
from book_analyzer.models.identifiers import content_hash, make_book_id, make_run_id
from book_analyzer.models.text_units import StructuralKind
from book_analyzer.text.normalize import NormalizeOptions, normalize_text
from book_analyzer.text.segment import split_paragraph_blocks, split_sentences
from tests.fixtures.make_epubs import FIXTURE_NAMES, build_all_fixtures

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "epubs"


@pytest.fixture(scope="module")
def fixtures() -> dict[str, Path]:
    return build_all_fixtures(FIXTURE_DIR)


# ---------------------------------------------------------------------------
# Discovery & validation
# ---------------------------------------------------------------------------


def test_discover_epubs_finds_fixtures(fixtures: dict[str, Path]) -> None:
    found = discover_epubs(FIXTURE_DIR)
    names = {p.name for p in found}
    assert set(fixtures) == set(FIXTURE_NAMES)
    for name in FIXTURE_NAMES:
        assert f"{name}.epub" in names
    assert len(found) >= len(fixtures)


def test_validate_normal_epub(fixtures: dict[str, Path]) -> None:
    result = validate_epub(fixtures["normal_chapters"])
    assert result.ok
    assert result.is_zip
    assert result.package_path is not None


def test_validate_empty_spine_is_zip_ok(fixtures: dict[str, Path]) -> None:
    result = validate_epub(fixtures["empty_spine"])
    assert result.ok  # container valid even if spine empty
    assert result.is_zip


# ---------------------------------------------------------------------------
# Reading order
# ---------------------------------------------------------------------------


def test_spine_reading_order(fixtures: dict[str, Path]) -> None:
    parsed = parse_epub(fixtures["normal_chapters"])
    hrefs = parsed.reading_order_hrefs
    assert len(hrefs) == 3
    assert hrefs[0].endswith("chapter1.xhtml")
    assert hrefs[1].endswith("chapter2.xhtml")
    assert hrefs[2].endswith("chapter3.xhtml")


def test_extracted_section_order_matches_spine(fixtures: dict[str, Path]) -> None:
    result = extract_book_or_raise(fixtures["normal_chapters"])
    assert result.success
    book = result.book
    joined = book.text_preserved
    assert joined.index("morning light") < joined.index("road had turned")
    assert joined.index("road had turned") < joined.index("Night fell")


def test_missing_toc_still_preserves_order(fixtures: dict[str, Path]) -> None:
    result = extract_book_or_raise(fixtures["missing_toc"])
    text = result.book.text_preserved
    assert text.index("First chapter") < text.index("Second chapter")


# ---------------------------------------------------------------------------
# Text integrity / no missing spaces
# ---------------------------------------------------------------------------


def test_no_merged_words_from_inline_tags() -> None:
    html = """<html><body><p>Hello <em>world</em> and <strong>friends</strong>.</p></body></html>"""
    extracted = extract_xhtml_text(html, href="test.xhtml")
    text = extracted.text
    assert "Hello world" in text
    assert "Helloworld" not in text
    assert "and friends" in text
    assert "andfriends" not in text


def test_malformed_html_does_not_merge_words(fixtures: dict[str, Path]) -> None:
    result = extract_book_or_raise(fixtures["malformed_html"])
    text = result.book.text_preserved
    assert re.search(r"across\s+removed", text)
    # Merged form must not appear in the preserved text (check raw text, not
    # space-stripped — removing spaces would synthesize "acrossremoved").
    assert "acrossremoved" not in text
    assert "inline tags" in text
    assert "inlinetags" not in text

def test_unicode_punctuation_preserved(fixtures: dict[str, Path]) -> None:
    result = extract_book_or_raise(fixtures["unicode_punctuation"])
    text = result.book.text_preserved
    assert "“" in text
    assert "It’s" in text or "It's" in text
    assert "café" in text
    assert "…" in text
    assert "—" in text or "–" in text


def test_normalization_keeps_original(fixtures: dict[str, Path]) -> None:
    result = extract_book_or_raise(fixtures["unicode_punctuation"])
    book = result.book
    soft_hyphen_paras = [p for p in book.paragraphs if "\u00ad" in p.text_preserved]
    assert soft_hyphen_paras, "fixture should include a soft-hyphenated word"
    for para in soft_hyphen_paras:
        assert para.text_normalized is not None
        assert "\u00ad" not in para.text_normalized
        assert para.text_preserved
    assert all(p.text_preserved for p in book.paragraphs)


def test_dialogue_paragraphs_preserved(fixtures: dict[str, Path]) -> None:
    result = extract_book_or_raise(fixtures["dialogue"])
    paras = [p for p in result.book.paragraphs if p.included_in_analysis]
    dialogue_paras = [p for p in paras if p.is_dialogue]
    assert len(dialogue_paras) >= 3
    assert any("Where are we going" in p.text_preserved for p in paras)
    narration = [p for p in paras if "wind answered" in p.text_preserved]
    assert narration and not narration[0].is_dialogue


def test_poetry_line_breaks_preserved(fixtures: dict[str, Path]) -> None:
    result = extract_book_or_raise(fixtures["poetry"])
    text = result.book.text_preserved
    assert "dark and deep" in text
    # Poetry should retain newlines rather than being smashed into one line.
    assert "lovely,\ndark" in text or "lovely,\r\ndark" in text
    assert "Line one of verse" in text
    assert "Line two of verse" in text


# ---------------------------------------------------------------------------
# Paragraph preservation & segmentation
# ---------------------------------------------------------------------------


def test_paragraph_preservation(fixtures: dict[str, Path]) -> None:
    result = extract_book_or_raise(fixtures["normal_chapters"])
    paras = result.book.paragraphs
    assert len(paras) >= 5
    # Distinct paragraphs should not be joined into one blob without separators
    assert any("Birds called" in p.text_preserved for p in paras)
    birds = next(p for p in paras if "Birds called" in p.text_preserved)
    assert "morning light" not in birds.text_preserved


def test_sentence_segmentation_offsets() -> None:
    text = "Hello world. How are you? I am fine!"
    parts = split_sentences(text)
    assert len(parts) == 3
    for start, end, chunk in parts:
        assert text[start:end] == chunk


def test_paragraph_block_offsets() -> None:
    text = "First para.\n\nSecond para.\n\nThird."
    blocks = split_paragraph_blocks(text)
    assert len(blocks) == 3
    assert blocks[0][2].startswith("First")
    assert blocks[1][2].startswith("Second")
    for start, end, chunk in blocks:
        assert text[start:end] == chunk
        assert chunk.strip()


def test_paragraph_and_sentence_offsets_absolute_within_section(
    fixtures: dict[str, Path],
) -> None:
    """char_start/char_end must locate a paragraph's/sentence's own text inside
    the parent section's reconstructed text_preserved (paragraphs joined with
    "\n\n"), i.e. offsets are absolute within the section rather than relative
    to each extracted HTML block."""
    result = extract_book_or_raise(fixtures["normal_chapters"])
    n_checked = 0
    for section in result.book.sections:
        for para in section.paragraphs:
            assert para.char_start is not None
            assert para.char_end is not None
            assert para.char_end - para.char_start == len(para.text_preserved)
            assert (
                section.text_preserved[para.char_start : para.char_end]
                == para.text_preserved
            )
            for sent in para.sentences:
                assert sent.char_start is not None
                assert sent.char_end is not None
                assert (
                    section.text_preserved[sent.char_start : sent.char_end]
                    == sent.text_preserved
                )
                n_checked += 1
    assert n_checked > 0


# ---------------------------------------------------------------------------
# Stable identifiers
# ---------------------------------------------------------------------------


def test_stable_book_id(fixtures: dict[str, Path]) -> None:
    path = fixtures["normal_chapters"]
    a = make_book_id(path, source_hash="abc")
    b = make_book_id(path, source_hash="abc")
    assert a == b
    c = make_book_id(path, source_hash="xyz")
    assert a != c


def test_stable_paragraph_and_sentence_ids(fixtures: dict[str, Path]) -> None:
    run = make_run_id()
    r1 = extract_book_or_raise(fixtures["normal_chapters"], run_id=run)
    r2 = extract_book_or_raise(fixtures["normal_chapters"], run_id=run)
    ids1 = [p.paragraph_id for p in r1.book.paragraphs]
    ids2 = [p.paragraph_id for p in r2.book.paragraphs]
    assert ids1 == ids2
    assert len(ids1) == len(set(ids1))

    sids1 = [s.sentence_id for s in r1.book.sentences]
    sids2 = [s.sentence_id for s in r2.book.sentences]
    assert sids1 == sids2
    assert all(s.sentence_id.startswith(s.paragraph_id) for s in r1.book.sentences)


def test_content_hash_integrity(fixtures: dict[str, Path]) -> None:
    result = extract_book_or_raise(fixtures["normal_chapters"])
    hashes = []
    for para in result.book.paragraphs:
        assert para.content_hash == content_hash(para.text_preserved)
        hashes.append(para.content_hash)
    # Distinct paragraph bodies should not all collapse to one hash.
    assert len(set(hashes)) >= 3


# ---------------------------------------------------------------------------
# Structural edge cases
# ---------------------------------------------------------------------------


def test_multi_chapter_file_splits(fixtures: dict[str, Path]) -> None:
    result = extract_book_or_raise(fixtures["multi_chapter_file"])
    book = result.book
    assert len(book.chapters) == 3
    assert [c.title for c in book.chapters] == ["Chapter 1", "Chapter 2", "Chapter 3"]
    text = book.text_preserved
    assert "Alpha paragraph" in text
    assert "Beta paragraph" in text
    assert "Gamma closes" in text
    assert text.index("Alpha paragraph") < text.index("Beta paragraph") < text.index("Gamma closes")


def test_chapter_split_across_files(fixtures: dict[str, Path]) -> None:
    result = extract_book_or_raise(fixtures["chapter_split_files"])
    book = result.book
    text = book.text_preserved
    assert "begins in the first file" in text
    assert "continuation of Chapter 1" in text
    assert "new chapter starts" in text
    ch1_sections = [
        s
        for s in book.sections
        if s.title and "Chapter 1" in s.title
    ]
    assert ch1_sections, "Chapter 1 section should exist after split-file merge"
    merged = ch1_sections[0]
    assert "continuation" in merged.text_preserved
    assert len(merged.source_hrefs) >= 2


def test_no_chapters_uses_neutral_sections(fixtures: dict[str, Path]) -> None:
    result = extract_book_or_raise(fixtures["no_chapters"])
    book = result.book
    assert len(book.sections) >= 1
    assert book.chapters == []
    kinds = {s.kind for s in book.sections}
    assert StructuralKind.NEUTRAL in kinds
    assert "Continuous prose" in book.text_preserved


def test_empty_spine_does_not_crash(fixtures: dict[str, Path]) -> None:
    result = extract_book(fixtures["empty_spine"])
    # Container is valid; empty spine yields a book with no extracted body text.
    assert result.success
    assert result.book is not None
    assert result.book.book_id
    assert not (result.book.text_preserved or "").strip()
    assert result.book.paragraphs == []


def test_normalize_split_word_repair() -> None:
    original = "This is a hyphen-\nated example."
    norm = normalize_text(original, NormalizeOptions(repair_split_words=True))
    assert "hyphenated" in norm.normalized
    assert norm.original == original
    assert norm.changed


# ---------------------------------------------------------------------------
# Arbitrary-layout hardening: EPUB3 nav, nested dirs, percent-encoding,
# non-UTF8 encodings, nonlinear spine, font obfuscation, anchor splitting,
# and package-at-root layouts.
# ---------------------------------------------------------------------------


def test_epub3_nav_extracts_chapters(fixtures: dict[str, Path]) -> None:
    parsed = parse_epub(fixtures["epub3_nav"])
    assert parsed.epub_version == "3.0"
    # EPUB 3 nav-only book: no NCX, navigation comes from the nav document.
    assert not parsed.ncx_points
    assert len(parsed.nav_points) >= 3
    assert any(pt.label == "Chapter 1" for pt in parsed.nav_points)

    result = extract_book_or_raise(fixtures["epub3_nav"])
    book = result.book
    assert len(book.chapters) == 3
    assert "engine hummed" in book.text_preserved
    assert "Landfall brought silence" in book.text_preserved


def test_epub3_nav_page_list_not_treated_as_toc(fixtures: dict[str, Path]) -> None:
    parsed = parse_epub(fixtures["epub3_nav"])
    # The page-list nav must never leak into the TOC nav points used for
    # chapter title evidence — only toc + (separately bucketed) landmarks.
    toc_hrefs_with_fragment = {pt.anchor for pt in parsed.nav_points if pt.anchor}
    assert "page1" not in toc_hrefs_with_fragment
    assert not any(pt.label in {"1", "2", "3"} for pt in parsed.nav_points)
    # Landmarks like "Cover" must not appear as TOC chapter labels either.
    assert not any(pt.label == "Cover" for pt in parsed.nav_points)


def test_nested_directories_duplicate_basenames_not_swapped(
    fixtures: dict[str, Path],
) -> None:
    result = extract_book_or_raise(fixtures["nested_directories"])
    book = result.book
    assert len(book.chapters) == 2

    by_href = {ch.provenance.source_href: ch for ch in book.chapters if ch.provenance}
    part1 = by_href.get("OPS/Text/part1/ch01.xhtml")
    part2 = by_href.get("OPS/Text/part2/ch01.xhtml")
    assert part1 is not None and part2 is not None

    assert "Part One" in part1.text_preserved
    assert "Part Two" not in part1.text_preserved
    assert "Part Two" in part2.text_preserved
    assert "Part One" not in part2.text_preserved
    # Nav titles must not cross-attach between duplicate basenames either.
    assert part1.title == "Chapter 1"
    assert part2.title == "Chapter 2"


def test_percent_encoded_hrefs_extracts_spaced_filenames(
    fixtures: dict[str, Path],
) -> None:
    parsed = parse_epub(fixtures["percent_encoded_hrefs"])
    # Manifest hrefs are stored decoded, matching the literal-space ZIP names.
    assert any(item.href == "OEBPS/Chapter One.xhtml" for item in parsed.manifest.values())

    result = extract_book_or_raise(fixtures["percent_encoded_hrefs"])
    book = result.book
    assert len(book.chapters) == 2
    assert "letter arrived by courier" in book.text_preserved
    assert "whole household already suspected" in book.text_preserved


def test_latin1_encoding_extracts_readable_text(fixtures: dict[str, Path]) -> None:
    result = extract_book_or_raise(fixtures["latin1_encoding"])
    book = result.book
    assert len(book.text_preserved.strip()) > 50
    assert "\ufffd" not in book.text_preserved
    assert "café" in book.text_preserved
    assert "naïve" in book.text_preserved
    assert "Résumés" in book.text_preserved or "résumés" in book.text_preserved.lower()


def test_nonlinear_spine_excludes_footnote_by_default(fixtures: dict[str, Path]) -> None:
    result = extract_book_or_raise(fixtures["nonlinear_spine"])
    book = result.book
    assert "train pulled away" in book.text_preserved
    assert "conductor announced" in book.text_preserved
    assert "Footnote" not in book.text_preserved
    assert "historical record" not in book.text_preserved
    assert len(book.chapters) == 2


def test_nonlinear_spine_can_include_footnote_when_configured(
    fixtures: dict[str, Path],
) -> None:
    result = extract_book_or_raise(
        fixtures["nonlinear_spine"],
        config=ExtractorConfig(include_non_linear_spine=True),
    )
    assert "Footnote" in result.book.text_preserved
    assert "historical record" in result.book.text_preserved


def test_font_obfuscation_only_validates_ok(fixtures: dict[str, Path]) -> None:
    result = validate_epub(fixtures["font_obfuscation_only"])
    assert result.ok
    assert result.possibly_drm is False
    assert not result.errors
    codes = {i.code for i in result.warnings}
    assert "font_obfuscation" in codes

    extracted = extract_book_or_raise(fixtures["font_obfuscation_only"])
    assert "typeface on the title page" in extracted.book.text_preserved


def test_anchor_chapters_splits_into_sections(fixtures: dict[str, Path]) -> None:
    result = extract_book_or_raise(fixtures["anchor_chapters"])
    book = result.book
    assert len(book.chapters) == 2
    assert "lighthouse keeper" in book.text_preserved
    assert "shopkeepers argued" in book.text_preserved
    titles = [c.title for c in book.chapters]
    assert titles == ["Chapter 1", "Chapter 2"]


def test_anchor_split_without_headings_uses_nav_anchors(fixtures: dict[str, Path]) -> None:
    """Anchor-based splitting fires even with no in-body headings at all."""
    result = extract_book_or_raise(fixtures["anchor_only"])
    book = result.book
    assert len(book.sections) == 2
    titles = [s.title for s in book.sections]
    assert "Section One" in titles
    assert "Section Two" in titles
    assert "first untitled section" in book.text_preserved
    assert "second untitled section" in book.text_preserved
    assert book.text_preserved.index("first untitled") < book.text_preserved.index(
        "second untitled"
    )


def test_opf_at_root_extracts_chapters(fixtures: dict[str, Path]) -> None:
    parsed = parse_epub(fixtures["opf_at_root"])
    assert parsed.package_path == "content.opf"
    assert any(item.href == "ch1.xhtml" for item in parsed.manifest.values())

    result = extract_book_or_raise(fixtures["opf_at_root"])
    book = result.book
    assert len(book.chapters) == 2
    assert "top of the zip" in book.text_preserved
    assert "OEBPS folder wraps" in book.text_preserved
