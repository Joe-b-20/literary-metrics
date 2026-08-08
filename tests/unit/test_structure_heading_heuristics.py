"""Heading / title heuristics that previously false-promoted prose to chapters."""

from __future__ import annotations

from book_analyzer.epub.html_extract import ExtractedBlock, HtmlExtractionResult
from book_analyzer.epub.parser import NavPoint, SpineItem
from book_analyzer.epub.structure import (
    _DocBundle,
    _anchor_points_for_href,
    _anchor_split_pieces,
    _index_nav,
    _is_chapter_heading,
    _is_gutenberg_license_only_title,
    _kind_from_title,
    _label_looks_like_chapter,
    _looks_like_illustration_label,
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


# ---------------------------------------------------------------------------
# Bracketed episode numerals (Ulysses-style "[ 1 ]", "[1]", "[ 18 ]")
# ---------------------------------------------------------------------------


def test_bracketed_chapter_numbers_recognized() -> None:
    for text in ("[1]", "[ 1 ]", "[18]", "[ 18 ]"):
        assert _looks_like_numbered_section(text), text
        assert _label_looks_like_chapter(text), text
        assert _kind_from_title(text) in {StructuralKind.CHAPTER, StructuralKind.PART}, text


def test_bracketed_lowercase_roman_footnote_glyphs_still_rejected() -> None:
    # Bracket support must not resurrect the lowercase-roman footnote false
    # positives that ``_looks_like_numbered_section`` already rejects.
    for text in ("[i]", "[ i ]", "[x]"):
        assert not _looks_like_numbered_section(text), text


# ---------------------------------------------------------------------------
# Illustration/figure/plate nav labels must never fragment real chapters
# ---------------------------------------------------------------------------


def test_illustration_labels_detected() -> None:
    for label in (
        "List of Illustrations",
        "Illustrations",
        "Illustration",
        "Figures",
        "Plate 3",
        "Frontispiece",
    ):
        assert _looks_like_illustration_label(label), label
    for label in ("Chapter 1", "Marley's Ghost", "The Texan"):
        assert not _looks_like_illustration_label(label), label


def _make_bundle(href: str, blocks: list[ExtractedBlock]) -> _DocBundle:
    spine = SpineItem(index=0, idref="body", href=href, media_type="application/xhtml+xml")
    extraction = HtmlExtractionResult(href=href, blocks=blocks)
    return _DocBundle(spine_item=spine, extraction=extraction, nav_titles=[])


def test_illustration_nav_points_excluded_from_anchor_split() -> None:
    href = "chapter.xhtml"
    stave_one = "The lighthouse keeper trimmed the wick. " * 30
    stave_two = "Down in the village the shopkeepers argued. " * 30
    blocks = [
        ExtractedBlock(text=stave_one, kind="paragraph", anchor_id="c1"),
        ExtractedBlock(text="A small engraving of Marley's ghost.", kind="paragraph", anchor_id="illus1"),
        ExtractedBlock(text=stave_two, kind="paragraph", anchor_id="c2"),
    ]
    bundle = _make_bundle(href, blocks)
    nav_points = [
        NavPoint(label="Chapter 1", href=href, anchor="c1", play_order=1, source="ncx"),
        NavPoint(
            label="List of Illustrations", href=href, anchor="illus1", play_order=2, source="ncx"
        ),
        NavPoint(label="Chapter 2", href=href, anchor="c2", play_order=3, source="ncx"),
    ]
    nav_by_href = _index_nav(nav_points)

    # The illustration anchor is never treated as a split boundary at all.
    resolved = _anchor_points_for_href(nav_by_href, href)
    assert [pt.anchor for pt in resolved] == ["c1", "c2"]

    pieces = _anchor_split_pieces(bundle, nav_by_href)
    assert pieces is not None
    chapters = [p for p in pieces if p.is_chapter_candidate]
    assert [c.title for c in chapters] == ["Chapter 1", "Chapter 2"]
    assert not any(p.title == "List of Illustrations" for p in pieces)
    # The illustration's caption text is absorbed into the surrounding
    # chapter rather than becoming its own tiny fragment.
    assert any(
        "Marley's ghost" in block.text for piece in pieces for block in piece.blocks
    )


def test_many_tiny_crosshead_anchors_do_not_fragment_chapter() -> None:
    """Ulysses-'Aeolus'-style crossheads: many small ALL-CAPS-titled anchors
    scattered through one large episode must not become fake chapters — the
    anchor split should bail out entirely in favor of heading/file-level
    fallback splitting."""
    href = "aeolus.xhtml"
    main_body = "Grossbooted draymen rolled barrels. " * 100
    blocks: list[ExtractedBlock] = [
        ExtractedBlock(text=main_body, kind="paragraph", anchor_id="main")
    ]
    nav_points = [
        NavPoint(label="Episode Six", href=href, anchor="main", play_order=1, source="ncx"),
    ]
    crossheads = [
        "IN THE HEART OF THE HIBERNIAN METROPOLIS",
        "GRANDLY THE COURT ARRAYED",
        "THE WEARER OF THE CROWN",
        "SHORT BUT TO THE POINT",
        "ERIN, GREEN GEM OF THE SILVER SEA",
    ]
    for i, headline in enumerate(crossheads, start=2):
        anchor = f"cross{i}"
        blocks.append(ExtractedBlock(text="A brief line of dialogue follows.", anchor_id=anchor))
        nav_points.append(
            NavPoint(label=headline, href=href, anchor=anchor, play_order=i, source="ncx")
        )
    bundle = _make_bundle(href, blocks)
    nav_by_href = _index_nav(nav_points)

    pieces = _anchor_split_pieces(bundle, nav_by_href)
    assert pieces is None


def test_license_only_nav_titles_do_not_exclude_literary_body() -> None:
    """PG essay files often share an href with a license nav point.

    After the license tail is split off, the literary remainder must not
    inherit the license title (which would mark it back_matter and exclude
    the essay from analysis — A Modest Proposal failure mode).
    """
    from book_analyzer.epub.structure import _split_documents

    href = "essay.xhtml"
    essay = ExtractedBlock(
        text=(
            "It is a melancholy object to those, who walk through this great town, "
            "or travel in the country, when they see the streets crowded with beggars."
        ),
        kind="paragraph",
    )
    license_heading = ExtractedBlock(
        text="THE FULL PROJECT GUTENBERG LICENSE",
        kind="heading",
        heading_level=1,
    )
    license_body = ExtractedBlock(
        text="Updated editions will replace the previous one—the old editions will be renamed. "
        * 20,
        kind="paragraph",
    )
    blocks = [essay, license_heading, license_body]
    spine = SpineItem(
        index=0,
        idref="essay",
        href=href,
        media_type="application/xhtml+xml",
        linear=True,
        properties=[],
    )
    extraction = HtmlExtractionResult(href=href, blocks=blocks, warnings=[], title_hint=None)
    bundle = _DocBundle(
        spine_item=spine,
        extraction=extraction,
        # Only license titles — the bug was falling back to these for the literary body.
        nav_titles=["THE FULL PROJECT GUTENBERG LICENSE"],
    )
    warnings: list[str] = []
    pieces = _split_documents([bundle], warnings, _index_nav([]))
    literary = [
        p
        for p in pieces
        if p.kind != StructuralKind.BACK_MATTER
        and any("melancholy object" in b.text for b in p.blocks)
    ]
    assert literary, "essay body must remain a non-back-matter section"
    assert literary[0].kind != StructuralKind.BACK_MATTER
    assert not _is_gutenberg_license_only_title(literary[0].title) if literary[0].title else True

