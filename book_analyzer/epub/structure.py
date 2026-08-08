"""Structural reconstruction of chapters and sections from EPUB evidence.

Never invents chapters when confidence is low — uses neutral sections instead.
Handles multi-file chapters, multi-chapter files, front matter, and missing TOC.
"""

from __future__ import annotations

import logging
import posixpath
import re
from dataclasses import dataclass, field
from dataclasses import replace as dc_replace
from urllib.parse import unquote

from book_analyzer.epub.html_extract import ExtractedBlock, HtmlExtractionResult
from book_analyzer.epub.parser import NavPoint, ParsedEpub, SpineItem
from book_analyzer.models.text_units import StructuralKind

logger = logging.getLogger(__name__)

# Shared word-number body for "Chapter One" / bare "Twelve" nav labels.
_WORD_NUMBER_BODY = (
    r"one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|"
    r"eighteen|nineteen|twenty"
)

_CHAPTER_HEADING_RE = re.compile(
    r"^\s*(?:"
    # Digits, roman glyphs, or word numbers ("Chapter One", "Stave Two").
    rf"chapter\s+([0-9ivxlcdm]+|{_WORD_NUMBER_BODY})"
    # Require "ch." or "ch " — never bare "ch" glued to letters ("Child").
    rf"|ch\.\s*([0-9]+|{_WORD_NUMBER_BODY})"
    rf"|ch\s+([0-9]+|{_WORD_NUMBER_BODY})"
    # Book/Part/Stave with digits, roman, OR word numbers ("STAVE ONE.").
    # Word numbers matter: Dickens-style stave labels are not roman numerals.
    rf"|(book|part|stave)\s+([0-9ivxlcdm]+|{_WORD_NUMBER_BODY})"
    r"|prologue|epilogue|introduction|afterword|interlude|appendix"
    r"|前言|章节|第\s*[0-9一二三四五六七八九十百千]+\s*章"
    r")\b",
    re.IGNORECASE,
)

# Valid Roman numerals only (rejects English words like "Did"/"Dill" that share
# the ivxlcdm character class under a naïve regex).
_ROMAN_NUMERAL_RE = re.compile(
    r"^M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})$",
    re.IGNORECASE,
)

# Gutenberg / legal clause markers ("1.A.", "1.E.1.") — not chapter titles.
_LICENSE_CLAUSE_RE = re.compile(r"^\s*\d+\.[A-Za-z](?:\.\d+)*\b")

# Broad match: reject license *clauses* / headings as chapter titles. Includes bare
# "Project Gutenberg" so "1.E. Project Gutenberg…" never becomes a chapter.
_GUTENBERG_LICENSE_TITLE_RE = re.compile(
    r"project\s+gutenberg|full\s+project\s+gutenberg\s+license|"
    r"gutenberg\s+literary\s+archive",
    re.IGNORECASE,
)

# Strict match: only the actual license / PG footer, not "Project Gutenberg eBook of…"
# title pages or edition-picker blurbs that mention the collection.
_GUTENBERG_LICENSE_ONLY_TITLE_RE = re.compile(
    r"(?:full\s+)?project\s+gutenberg\S*\s+license|"
    r"gutenberg\s+literary\s+archive|"
    r"start:\s*full\s+license|"
    r"\*\*\*\s*end\s+of\s+(?:the\s+)?project\s+gutenberg",
    re.IGNORECASE,
)

# In-body split point where the PG license/footer begins inside a chapter file.
_GUTENBERG_LICENSE_BODY_START_RE = re.compile(
    r"(?:"
    r"\*\*\*\s*end\s+of\s+(?:the\s+)?project\s+gutenberg|"
    r"start:\s*full\s+license|"
    r"the\s+full\s+project\s+gutenberg\S*\s+license|"
    r"^\s*full\s+license\s*$"
    r")",
    re.IGNORECASE,
)

_WORD_NUMBER_RE = re.compile(
    rf"^(?:{_WORD_NUMBER_BODY})$",
    re.IGNORECASE,
)

_FRONTISH_ALLCAPS_RE = re.compile(
    r"^(?:from\s+the\s+pages|the\s+world\s+of|a\s+note\s+on|"
    r"about\s+(?:this|the)\b|other\s+books|also\s+by)\b",
    re.IGNORECASE,
)

# Numbered section titles that are not prefixed with "Chapter" (e.g. "1 THE TEXAN").
# Kept as a compiled regex for callers/tests; semantic matching uses helpers below.
_NUMBERED_SECTION_RE = re.compile(
    r"^\s*(?:"
    rf"(?i:chapter\s+(?:[0-9]{{1,4}}|[ivxlcdm]{{1,8}}|{_WORD_NUMBER_BODY})\b(?:\W+\S*)?)"
    rf"|(?i:ch\.\s*(?:[0-9]{{1,4}}|[ivxlcdm]{{1,8}}|{_WORD_NUMBER_BODY})\b(?:\W+\S*)?)"
    rf"|(?i:ch\s+(?:[0-9]{{1,4}}|[ivxlcdm]{{1,8}}|{_WORD_NUMBER_BODY})\b(?:\W+\S*)?)"
    # Arabic + title; negative lookahead rejects "1.C." license clauses.
    r"|(?i:[0-9]{1,4}(?!\.[A-Za-z]\b)(?:[.:)\-–—]\s+|\s+)\S+)"
    # Multi-char roman + title (validated further by _is_roman_numeral).
    r"|(?i:[ivxlcdm]{2,8}\b(?:[.:)\-–—]\s*|\s+)\S+)"
    # Single-letter roman + ALL-CAPS remainder ("I THE TEXAN"), not "I mentioned".
    r"|(?:[IVX]\b(?:[.:)\-–—]+\s*\S+|\s+[A-Z][A-Z0-9'’\-]*(?:\s+[A-Z0-9'’\-]*)*))"
    r")"
)

_FRONT_MATTER_RE = re.compile(
    r"^\s*(title\s*page|copyright|contents|table\s+of\s+contents|"
    r"dedication|acknowledgements?|foreword|preface)\s*[.:]?\s*$",
    re.IGNORECASE,
)

_TOC_TITLE_RE = re.compile(
    r"^\s*(table\s+of\s+contents|contents)\s*[.:]?\s*$",
    re.IGNORECASE,
)

_BACK_MATTER_TITLE_RE = re.compile(
    r"^\s*(about\s+the\s+author|also\s+by\b.*|buy\s+the\s+book|"
    r"footnotes?|endnotes?|notes|index|acknowledg(?:e)?ments?|"
    r"what.?s\s+next\b.*|"
    r".*project\s+gutenberg.*license.*)\s*$",
    re.IGNORECASE,
)

_CHAPTER_KINDS = {
    StructuralKind.CHAPTER,
    StructuralKind.PROLOGUE,
    StructuralKind.EPILOGUE,
    StructuralKind.INTRODUCTION,
    StructuralKind.AFTERWORD,
    StructuralKind.INTERLUDE,
}

# Nav/NCX labels for illustration lists and individual plates/figures. These
# are a strong navigational signal but never mark a *chapter* boundary — in
# Gutenberg-style EPUBs a "List of Illustrations" nav cluster often points
# straight into the middle of a chapter file (next to where the image is
# inserted), and naively anchor-splitting on them fragments the chapter.
_ILLUSTRATION_LABEL_RE = re.compile(
    r"^(?:list\s+of\s+)?(?:illustrations?|figures?|plates?|frontispiece)\b",
    re.IGNORECASE,
)

# Minimum non-heading body chars for a split piece to become a chapter candidate.
# Title-only TOC stubs have body_chars == 0 after the heading is excluded; any real
# paragraph (even short fixture prose) should clear this bar for nav-titled files.
_MIN_CHAPTER_BODY_CHARS = 1
# Internal heading splits need a fuller paragraph so TOC leftovers / footnote
# glyphs with a line or two of text do not become analysis chapters.
_MIN_SPLIT_CHAPTER_BODY_CHARS = 100
# Body-rich nav-titled documents clear the extractor min_chapter_confidence (0.65).
_NAV_BODY_RICH_CONFIDENCE = 0.78
_NAV_BODY_RICH_CHARS = 400
# Minimum body chars for an anchor-delimited fragment to become a chapter
# candidate. Anchors are a strong navigational signal (an author/toolchain
# explicitly pointed at this exact spot), so the bar is lower than the
# heading-split minimum, but still high enough to skip stray empty anchors —
# as long as the anchor's own label reads like a real chapter/section title.
_MIN_ANCHOR_SPLIT_BODY_CHARS = 20
# Anchors whose label does NOT look like a chapter/numbered-section title
# (e.g. bare crossheads, illustration captions that slipped past the label
# filter) need much more body text before we trust them as chapter
# boundaries — small unlabeled fragments are far more likely to be
# navigational noise than real chapters.
_MIN_ANCHOR_SPLIT_BODY_CHARS_UNLABELED = 500
_ANCHOR_SPLIT_CONFIDENCE = 0.75

_KIND_FROM_LABEL = [
    (re.compile(r"prologue", re.I), StructuralKind.PROLOGUE),
    (re.compile(r"epilogue", re.I), StructuralKind.EPILOGUE),
    (re.compile(r"introduction|foreword|preface", re.I), StructuralKind.INTRODUCTION),
    (re.compile(r"afterword", re.I), StructuralKind.AFTERWORD),
    (re.compile(r"interlude", re.I), StructuralKind.INTERLUDE),
    (re.compile(r"appendix", re.I), StructuralKind.APPENDIX),
    (re.compile(r"^(book|part)\b", re.I), StructuralKind.PART),
    # Stave / canto / etc. are chapter-level literary divisions, not parts.
    (re.compile(r"^stave\b|^canto\b", re.I), StructuralKind.CHAPTER),
    (re.compile(r"^chapter\b|^ch\.?\b", re.I), StructuralKind.CHAPTER),
    (re.compile(r"^\s*\d+\s+\S", re.I), StructuralKind.CHAPTER),
]


@dataclass
class RawSectionDraft:
    """Intermediate structural unit before ID assignment and segmentation."""

    index: int
    title: str | None
    kind: StructuralKind
    confidence: float
    boundary_reason: str
    source_hrefs: list[str] = field(default_factory=list)
    spine_indices: list[int] = field(default_factory=list)
    blocks: list[ExtractedBlock] = field(default_factory=list)
    chapter_title: str | None = None
    is_chapter_candidate: bool = False


@dataclass
class StructureResult:
    """Outcome of structural reconstruction."""

    sections: list[RawSectionDraft]
    warnings: list[str] = field(default_factory=list)


@dataclass
class _DocBundle:
    spine_item: SpineItem
    extraction: HtmlExtractionResult
    nav_titles: list[str] = field(default_factory=list)


def reconstruct_structure(
    parsed: ParsedEpub,
    documents: list[tuple[SpineItem, HtmlExtractionResult]],
) -> StructureResult:
    """Reconstruct sections/chapters from spine documents and navigation cues.

    Strategy
    --------
    1. Build per-document bundles with optional nav/NCX title hints.
    2. Split documents that contain multiple chapter headings.
    3. Merge consecutive documents that continue the same chapter
       (no new heading, nav points to same label, short continuation files).
    4. When no confident chapter boundaries exist, emit neutral sections
       (one per spine document) rather than inventing chapters.
    """
    warnings: list[str] = []
    if not documents:
        warnings.append("No content documents available for structural reconstruction.")
        return StructureResult(sections=[], warnings=warnings)

    nav_by_href = _index_nav(parsed.nav_points + parsed.ncx_points)
    bundles = [
        _DocBundle(
            spine_item=spine,
            extraction=extraction,
            nav_titles=_titles_for_href(nav_by_href, spine.href),
        )
        for spine, extraction in documents
    ]

    # Detect whether the book has any confident chapter signal at all.
    chapter_signals = sum(
        1
        for b in bundles
        for block in b.extraction.blocks
        if _is_chapter_heading(block)
    )
    nav_chapter_signals = sum(
        1 for pts in nav_by_href.values() for p in pts if _label_looks_like_chapter(p.label)
    )
    # A document with >=2 distinct in-body anchors targeted by nav/NCX is
    # strong chapter evidence even when the anchor labels don't look like
    # "Chapter N" (e.g. bare poem/section titles).
    anchor_multi_hrefs = sum(
        1
        for b in bundles
        if len(_anchor_points_for_href(nav_by_href, b.spine_item.href)) >= 2
    )

    has_chapter_evidence = (
        chapter_signals > 0 or nav_chapter_signals >= 1 or anchor_multi_hrefs >= 1
    )

    if not has_chapter_evidence:
        logger.info(
            "No confident chapter boundaries; emitting %d neutral sections",
            len(bundles),
        )
        sections = [
            RawSectionDraft(
                index=i,
                title=b.nav_titles[0] if b.nav_titles else b.extraction.title_hint,
                kind=StructuralKind.NEUTRAL,
                confidence=0.4,
                boundary_reason="neutral_spine_document_no_chapter_evidence",
                source_hrefs=[b.spine_item.href],
                spine_indices=[b.spine_item.index],
                blocks=list(b.extraction.blocks),
                is_chapter_candidate=False,
            )
            for i, b in enumerate(bundles)
        ]
        # Mark likely front/back matter by title heuristics without inventing chapters.
        for sec in sections:
            if sec.title and _FRONT_MATTER_RE.match(sec.title.strip()):
                sec.kind = StructuralKind.FRONT_MATTER
                sec.confidence = 0.6
                sec.boundary_reason = "front_matter_title_heuristic"
            elif sec.title and _BACK_MATTER_TITLE_RE.match(sec.title.strip()):
                sec.kind = StructuralKind.BACK_MATTER
                sec.confidence = 0.6
                sec.boundary_reason = "back_matter_title_heuristic"
        return StructureResult(sections=sections, warnings=warnings)

    # Split multi-chapter documents, then merge continuations.
    pieces = _split_documents(bundles, warnings, nav_by_href)
    sections = _merge_continuations(pieces, warnings)

    # Re-index
    for i, sec in enumerate(sections):
        sec.index = i

    logger.info(
        "Reconstructed %d sections (%d chapter candidates)",
        len(sections),
        sum(1 for s in sections if s.is_chapter_candidate),
    )
    return StructureResult(sections=sections, warnings=warnings)


def _normalize_href_key(href: str) -> str:
    """Unquote + normalize-path + casefold a href for stable dict-key comparison.

    Using a single normalized key (rather than fuzzy ``endswith`` checks)
    means nav/NCX titles are only ever attached to the exact document they
    target — critical when two different directories share a basename
    (``Text/part1/ch01.xhtml`` vs ``Text/part2/ch01.xhtml``).
    """
    if not href:
        return ""
    decoded = unquote(href.split("#", 1)[0])
    return posixpath.normpath(decoded).casefold() if decoded else ""


def _index_nav(points: list[NavPoint]) -> dict[str, list[NavPoint]]:
    by_href: dict[str, list[NavPoint]] = {}
    for pt in points:
        key = _normalize_href_key(pt.href)
        by_href.setdefault(key, []).append(pt)
    return by_href


def _nav_points_for_href(
    nav_by_href: dict[str, list[NavPoint]], href: str
) -> list[NavPoint]:
    """Resolve nav/NCX points for a spine href.

    Exact normalized-path match is tried first. A basename-only fallback is
    used only when it is unambiguous (exactly one candidate href shares that
    basename) — this tolerates minor relative-path prefix differences without
    ever cross-attaching points from one duplicate-basename file to another.
    """
    key = _normalize_href_key(href)
    pts = nav_by_href.get(key)
    if pts is None and key:
        base = posixpath.basename(key)
        candidates = [k for k in nav_by_href if posixpath.basename(k) == base]
        if len(candidates) == 1:
            pts = nav_by_href[candidates[0]]
    return list(pts or [])


def _titles_for_href(nav_by_href: dict[str, list[NavPoint]], href: str) -> list[str]:
    """Nav/NCX titles whose href resolves to the same document as *href*."""
    titles: list[str] = []
    for pt in _nav_points_for_href(nav_by_href, href):
        if pt.label and pt.label not in titles:
            titles.append(pt.label)
    return titles


def _looks_like_illustration_label(label: str | None) -> bool:
    """True for nav/NCX labels naming an illustration list or plate/figure.

    These are real navigational targets but never chapter boundaries — see
    ``_ILLUSTRATION_LABEL_RE`` for the motivating Gutenberg-EPUB shape.
    """
    if not label:
        return False
    return bool(_ILLUSTRATION_LABEL_RE.match(label.strip()))


def _anchor_points_for_href(
    nav_by_href: dict[str, list[NavPoint]], href: str
) -> list[NavPoint]:
    """Distinct anchor-bearing nav/NCX points targeting the same document.

    Order follows nav/NCX document order; only the first point for each
    distinct anchor is kept (duplicate nav entries for the same anchor are
    collapsed rather than double-counted as separate split boundaries).
    Uses the same href resolution as :func:`_titles_for_href` so path-prefix
    mismatches cannot attach titles while silently dropping anchors.
    Illustration/figure/plate nav labels are excluded entirely — they are
    never chapter boundaries and would otherwise fragment the chapter they
    point into (see ``_looks_like_illustration_label``).
    """
    pts = _nav_points_for_href(nav_by_href, href)
    seen: set[str] = set()
    ordered: list[NavPoint] = []
    for pt in pts:
        if not pt.anchor:
            continue
        if _looks_like_illustration_label(pt.label):
            continue
        anchor = unquote(pt.anchor)
        if anchor in seen:
            continue
        seen.add(anchor)
        ordered.append(
            NavPoint(
                label=pt.label,
                href=pt.href,
                anchor=anchor,
                play_order=pt.play_order,
                level=pt.level,
                source=pt.source,
            )
        )
    return ordered


def _is_roman_numeral(text: str) -> bool:
    token = text.strip()
    return bool(token) and bool(_ROMAN_NUMERAL_RE.fullmatch(token))


def _looks_like_allcaps_section_title(text: str) -> bool:
    """Short ALL-CAPS nav labels used as section markers (e.g. Beloved)."""
    stripped = text.strip()
    if not stripped or len(stripped) > 60:
        return False
    if _FRONTISH_ALLCAPS_RE.match(stripped):
        return False
    letters = [c for c in stripped if c.isalpha()]
    if len(letters) < 3:
        return False
    upper = sum(1 for c in letters if c.isupper())
    if upper / len(letters) < 0.85:
        return False
    # Reject long prose that happens to be shouted.
    if stripped.count(" ") > 8 or stripped.count(". ") >= 1:
        return False
    return True


def _looks_like_numbered_section(text: str) -> bool:
    """True for real numbered/roman section titles; rejects prose false positives."""
    stripped = text.strip()
    if not stripped:
        return False
    if _LICENSE_CLAUSE_RE.match(stripped) or _GUTENBERG_LICENSE_TITLE_RE.search(stripped):
        return False
    # Author initials / signature lines ("C. D.", "J. R. R.") share the roman
    # character class with real numerals; never treat them as chapter titles.
    if re.fullmatch(r"(?:[A-Za-z]\.\s*)+[A-Za-z]\.?", stripped):
        return False
    # Bare chapter numbers used as nav labels ("1", "12") or roman ("I", "II").
    if re.fullmatch(r"[0-9]{1,4}", stripped):
        return True
    # Bracketed episode/section numerals ("[ 1 ]", "[1]", "[ 18 ]") — used by
    # e.g. Ulysses episodes instead of "Chapter N" headings.
    if re.fullmatch(r"\[\s*[0-9]{1,4}\s*\]", stripped):
        return True
    if _is_roman_numeral(stripped) and len(stripped) <= 15:
        # Chapter romans are uppercase ("I", "II"); lowercase "i"/"c"/"l" are footnotes.
        if stripped != stripped.upper():
            return False
        return True
    if _WORD_NUMBER_RE.fullmatch(stripped):
        return True

    # Arabic + title ("1 THE TEXAN", "124 WAS SPITEFUL") — not "1.C. License…".
    m = re.match(
        r"^([0-9]{1,4})(?!\.[A-Za-z]\b)(?:[.:)\-–—]\s+|\s+)(\S.+)$",
        stripped,
    )
    if m:
        return _numbered_rest_is_title(m.group(2), stripped)

    # Roman + title ("IV - How Candide…", "XI. History").
    m = re.match(
        r"^([ivxlcdm]{1,8})\b(?:[.:)\-–—]\s*|\s+)(\S.+)$",
        stripped,
        re.IGNORECASE,
    )
    if m and _is_roman_numeral(m.group(1)):
        rest = m.group(2)
        first_word = rest.split()[0] if rest.split() else ""
        # Single-letter roman: allow ALL-CAPS ("I THE TEXAN") or punctuated
        # titles ("I - How…"); reject prose ("I mentioned…").
        if len(m.group(1)) == 1:
            after = stripped[len(m.group(1)) :].lstrip()
            punctuated = bool(after and after[0] in ".:)-–—")
            if not (first_word.isupper() or punctuated):
                return False
        return _numbered_rest_is_title(rest, stripped)

    # Explicit chapter/ch. forms (safe: no "Child"); include word numbers.
    # Allow up to 4 digits so titles like "Chapter 1919" (Sula) still match.
    if re.match(
        rf"(?i)^\s*(?:chapter\s+|ch\.\s*|ch\s+)"
        rf"(?:[0-9]{{1,4}}|[ivxlcdm]{{1,8}}|{_WORD_NUMBER_BODY})\b",
        stripped,
    ):
        # Reject long prose that merely opens with a chapter cue.
        if len(stripped) > 80:
            return False
        return True
    return False


def _numbered_rest_is_title(rest: str, full: str) -> bool:
    """Reject full-paragraph 'headings' even when a number prefix matches."""
    if len(full) > 120:
        return False
    if len(full) > 80 and full.count(". ") >= 1:
        return False
    # Dialogue / questions are almost never chapter titles.
    if full.endswith("?") and len(full) > 20:
        return False
    if rest.count(". ") >= 2:
        return False
    return True


def _is_chapter_heading(block: ExtractedBlock) -> bool:
    text = block.text.strip()
    if not text:
        return False
    if _TOC_TITLE_RE.match(text) or _BACK_MATTER_TITLE_RE.match(text) or _FRONT_MATTER_RE.match(text):
        return False
    if _LICENSE_CLAUSE_RE.match(text) or _GUTENBERG_LICENSE_TITLE_RE.search(text[:80]):
        return False
    if _CHAPTER_HEADING_RE.match(text):
        # "Chapter N …" at the start of a long prose paragraph is narrative,
        # not a structural heading (critical for TOC-vs-body discrimination).
        if len(text) > 80:
            return False
        if text.count(". ") >= 1 and len(text) > 50:
            return False
        return True
    if _looks_like_numbered_section(text):
        return True
    # Do NOT treat every short h1/h2 as a chapter — that turns TOC link lists
    # and publisher ads ("Buy the Book") into empty analysis chapters.
    return False


def _label_looks_like_chapter(label: str) -> bool:
    if not label:
        return False
    text = label.strip()
    if _TOC_TITLE_RE.match(text) or _BACK_MATTER_TITLE_RE.match(text) or _FRONT_MATTER_RE.match(text):
        return False
    if _GUTENBERG_LICENSE_TITLE_RE.search(text):
        return False
    if _CHAPTER_HEADING_RE.match(text) or _looks_like_numbered_section(text):
        return True
    if _looks_like_allcaps_section_title(text):
        return True
    return False


def _kind_from_title(title: str | None) -> StructuralKind:
    if not title:
        return StructuralKind.CHAPTER
    stripped = title.strip()
    if _TOC_TITLE_RE.match(stripped) or _FRONT_MATTER_RE.match(stripped):
        return StructuralKind.FRONT_MATTER
    if _BACK_MATTER_TITLE_RE.match(stripped) or _is_gutenberg_license_only_title(stripped):
        return StructuralKind.BACK_MATTER
    for pattern, kind in _KIND_FROM_LABEL:
        if pattern.search(stripped):
            return kind
    # Explicit chapter/stave/part cues (incl. word-number forms) before the
    # weaker ALL-CAPS heuristic — "STAVE ONE." must not depend on shout-case.
    if _CHAPTER_HEADING_RE.match(stripped) or _looks_like_numbered_section(stripped):
        return StructuralKind.CHAPTER
    if _looks_like_allcaps_section_title(stripped):
        return StructuralKind.CHAPTER
    # Short unlabeled titles without chapter cues stay neutral.
    if len(stripped) < 80:
        return StructuralKind.NEUTRAL
    # Long strings are almost always prose mistaken for a title — never CHAPTER.
    return StructuralKind.NEUTRAL


def _is_gutenberg_license_only_title(text: str | None) -> bool:
    """True only for the PG license/footer itself, not PG title-page blurbs."""
    if not text:
        return False
    return bool(_GUTENBERG_LICENSE_ONLY_TITLE_RE.search(text.strip()))


def _gutenberg_license_block_index(blocks: list[ExtractedBlock]) -> int | None:
    """Return the first block index where the Project Gutenberg license/footer begins.

    Many PG EPUBs append the full license to the last chapter file. Returning that
    split point lets literary body stay a chapter while the license is back matter.
    """
    for i, block in enumerate(blocks):
        head = (block.text or "")[:120]
        if _GUTENBERG_LICENSE_BODY_START_RE.search(head):
            return i
        if block.kind == "heading" and _is_gutenberg_license_only_title(block.text):
            return i
    return None


def _nav_signals_license_only(bundle: _DocBundle) -> bool:
    """True when every non-empty nav/title hint is a license title (no literary nav)."""
    titles = [t.strip() for t in bundle.nav_titles if t and t.strip()]
    hint = (bundle.extraction.title_hint or "").strip()
    if hint:
        titles.append(hint)
    if not titles:
        return False
    return all(_is_gutenberg_license_only_title(t) for t in titles)


def _looks_like_prose_sentence(text: str) -> bool:
    """Heuristic: first-paragraph prose mistaken for a section title."""
    stripped = text.strip()
    if not stripped:
        return False
    if stripped.endswith((".", "?", "!")) and len(stripped) > 40:
        return True
    if stripped.count(",") >= 2 and len(stripped) > 50:
        return True
    if re.match(
        r"^[A-Z][\w'’\-]+\s+"
        r"(was|were|said|had|has|is|are|could|would|did|looked|asked|told|went|came)\b",
        stripped,
    ):
        return True
    return False


def _sanitize_section_title(title: str | None) -> str | None:
    """Drop prose-length 'titles' that are really the first paragraph."""
    if not title:
        return None
    stripped = title.strip()
    if not stripped:
        return None
    if _LICENSE_CLAUSE_RE.match(stripped) or _GUTENBERG_LICENSE_TITLE_RE.search(stripped[:80]):
        return None

    # Numbered opening on a longer paragraph → keep only the short title sentence.
    # Do NOT truncate "1. THE TEXAN" / "XI. History" where ". " is title punctuation.
    if ". " in stripped:
        first, rest = re.split(r"\.\s+", stripped, maxsplit=1)
        first, rest = first.strip(), rest.strip()
        first_is_heading = bool(
            _looks_like_numbered_section(first)
            or _looks_like_allcaps_section_title(first)
            or _CHAPTER_HEADING_RE.match(first)
        )
        if 0 < len(first) <= 60 and first_is_heading:
            bare_numeral = bool(
                re.fullmatch(r"[0-9]{1,4}", first) or _is_roman_numeral(first)
            )
            if bare_numeral and rest:
                # "1. THE TEXAN" / "XI. History. Trailing prose…" → keep numeral + title clause.
                title_clause = re.split(r"\.\s+", rest, maxsplit=1)[0].strip()
                candidate = f"{first}. {title_clause}"
                if (
                    title_clause
                    and len(candidate) <= 80
                    and len(title_clause) <= 60
                    and not _looks_like_prose_sentence(title_clause)
                ):
                    return candidate
            return first

    looks_like_heading = bool(
        _CHAPTER_HEADING_RE.match(stripped)
        or _looks_like_numbered_section(stripped)
        or _looks_like_allcaps_section_title(stripped)
    )
    if looks_like_heading and (
        len(stripped) > 80 or (stripped.count(". ") >= 1 and len(stripped) > 50)
    ):
        return None
    if len(stripped) > 80 and not looks_like_heading:
        return None
    if stripped.count(". ") >= 1 and len(stripped) > 60 and not looks_like_heading:
        return None
    if not looks_like_heading and _looks_like_prose_sentence(stripped):
        return None
    return stripped


def _body_char_count(blocks: list[ExtractedBlock]) -> int:
    """Count characters excluding a leading heading/title block."""
    if not blocks:
        return 0
    start = 0
    if _is_chapter_heading(blocks[0]) or blocks[0].kind == "heading":
        start = 1
    return sum(len(b.text.strip()) for b in blocks[start:])


def _best_nav_title(titles: list[str]) -> str | None:
    """Prefer a chapter-like nav label when a file has several."""
    if not titles:
        return None
    for t in titles:
        if t and _label_looks_like_chapter(t):
            return t
    return titles[0]


def _is_toc_like_document(bundle: _DocBundle) -> bool:
    """True when a spine document is a TOC listing rather than chapter body.

    Nav labels like ``CONTENTS`` alone are not enough — Project Gutenberg often
    puts a Contents nav point on the same file as Stave/Chapter 1. Only treat
    the document as TOC when the body is a short title listing.
    """
    blocks = bundle.extraction.blocks
    body_chars = _body_char_count(blocks)

    chapterish = 0
    prose_chars = 0
    for block in blocks:
        text = block.text.strip()
        if not text:
            continue
        if _TOC_TITLE_RE.match(text):
            continue
        # Use the full heading heuristic (rejects long prose that merely starts
        # with "Chapter N" / "Chapter nineteen…").
        if _is_chapter_heading(block):
            chapterish += 1
            continue
        if block.kind == "heading" and len(text) < 80:
            chapterish += 1
            continue
        prose_chars += len(text)

    # Several chapter-title lines with essentially no intervening prose → TOC.
    looks_like_listing = chapterish >= 3 and prose_chars < 40

    nav_says_contents = any(
        t and _TOC_TITLE_RE.match(t.strip()) for t in bundle.nav_titles
    )
    hint = bundle.extraction.title_hint
    hint_says_contents = bool(hint and _TOC_TITLE_RE.match(hint.strip()))

    if nav_says_contents or hint_says_contents:
        # Trust Contents nav only when the body is a thin title listing.
        # Body-rich files that share a Contents nav point (common in PG) are
        # chapter documents and must be split normally.
        if prose_chars >= 80:
            return False
        return looks_like_listing or body_chars < 80

    if len(blocks) < 3:
        return False

    return looks_like_listing


def _anchor_split_pieces(
    bundle: _DocBundle, nav_by_href: dict[str, list[NavPoint]]
) -> list[RawSectionDraft] | None:
    """Split a single-file document at nav/NCX anchor targets, when safe.

    Some EPUBs pack several logical chapters/sections into one XHTML file
    and rely purely on ``href#anchor`` navigation (no internal headings) to
    distinguish them. This only fires when at least two *distinct* anchors
    for this document actually resolve to a block in the extracted content
    (:attr:`ExtractedBlock.anchor_id`) — anchors referenced by nav but absent
    from the document are never invented into a boundary.
    """
    anchor_points = _anchor_points_for_href(nav_by_href, bundle.spine_item.href)
    if len(anchor_points) < 2:
        return None

    blocks = bundle.extraction.blocks
    anchor_to_index: dict[str, int] = {}
    for i, block in enumerate(blocks):
        if block.anchor_id and block.anchor_id not in anchor_to_index:
            anchor_to_index[block.anchor_id] = i

    seen_idx: set[int] = set()
    ordered: list[tuple[NavPoint, int]] = []
    for pt in anchor_points:
        idx = anchor_to_index.get(pt.anchor or "")
        if idx is None or idx in seen_idx:
            continue
        seen_idx.add(idx)
        ordered.append((pt, idx))
    if len(ordered) < 2:
        return None
    ordered.sort(key=lambda pair: pair[1])

    def _is_strong_chapter_label(title: str | None) -> bool:
        """Explicit chapter/numbered cues only — deliberately excludes the
        bare ALL-CAPS heuristic, which also matches short crossheads
        (e.g. Ulysses' "Aeolus" headlines) that must not get the relaxed
        body-length bar meant for real chapter titles."""
        return bool(title) and (
            bool(_CHAPTER_HEADING_RE.match(title)) or _looks_like_numbered_section(title)
        )

    # When a document has both real chapter anchors (Stave One, Chapter N, …)
    # and caption-like illustration/crosshead / subtitle anchors, keep ONLY
    # the strong chapter labels as split points. Otherwise illustration
    # captions ("Marley's Ghost") and section subtitles ("THE FIRST OF THE
    # THREE SPIRITS") steal the body from the real stave/chapter boundary
    # (Christmas Carol / Ulysses failure mode).
    strong_ordered = [
        (pt, idx)
        for pt, idx in ordered
        if _is_strong_chapter_label(
            _sanitize_section_title(pt.label) or (pt.label.strip() if pt.label else None)
        )
    ]
    if len(strong_ordered) >= 2:
        ordered = strong_ordered
    elif len(strong_ordered) == 1 and len(ordered) >= 3:
        # One real chapter cue drowned in caption/subtitle anchors: still
        # prefer heading-based splitting so a lone "STAVE ONE." is recovered
        # from the body Hn rather than from a caption-dominated anchor list.
        logger.debug(
            "Rejecting anchor split for %s: only 1 strong chapter label "
            "among %d anchors (illustration/crosshead-dominated)",
            bundle.spine_item.href,
            len(ordered),
        )
        return None
    elif len(ordered) >= 3 and len(strong_ordered) == 0:
        # Zero real chapter labels among many anchors → illustration /
        # crosshead cluster. Fall back to heading-based / file-level splitting
        # rather than inventing fake chapter boundaries from captions.
        logger.debug(
            "Rejecting anchor split for %s: only %d strong chapter label(s) "
            "among %d anchors (illustration/crosshead-dominated)",
            bundle.spine_item.href,
            len(strong_ordered),
            len(ordered),
        )
        return None

    # Precompute each candidate chunk's body size and whether its own label
    # reads like a real chapter/section title. This lets us both (a) require
    # more body text before trusting an unlabeled anchor as a chapter, and
    # (b) detect the "many tiny anchor fragments clustered around one huge
    # remainder" shape that crosshead/illustration anchors produce, and bail
    # out to heading-based / file-level splitting instead of inventing fake
    # chapters.
    chunk_info: list[tuple[str | None, int]] = []
    for pos, (pt, start) in enumerate(ordered):
        end = ordered[pos + 1][1] if pos + 1 < len(ordered) else len(blocks)
        chunk = blocks[start:end]
        title = _sanitize_section_title(pt.label) or (pt.label.strip() if pt.label else None)
        chunk_info.append((title, _body_char_count(chunk)))

    tiny_unlabeled = sum(
        1
        for title, body_chars in chunk_info
        if body_chars < _MIN_ANCHOR_SPLIT_BODY_CHARS_UNLABELED
        and not _is_strong_chapter_label(title)
    )
    if len(chunk_info) >= 4 and tiny_unlabeled >= max(3, int(len(chunk_info) * 0.6)):
        logger.debug(
            "Rejecting anchor split for %s: %d/%d fragments are tiny and "
            "unlabeled (illustration/crosshead-like anchor cluster)",
            bundle.spine_item.href,
            tiny_unlabeled,
            len(chunk_info),
        )
        return None

    pieces: list[RawSectionDraft] = []
    first_idx = ordered[0][1]
    if first_idx > 0 and any(b.text.strip() for b in blocks[:first_idx]):
        pieces.append(
            RawSectionDraft(
                index=0,
                title=None,
                kind=StructuralKind.FRONT_MATTER
                if bundle.spine_item.index == 0
                else StructuralKind.NEUTRAL,
                confidence=0.5,
                boundary_reason="content_before_first_anchor",
                source_hrefs=[bundle.spine_item.href],
                spine_indices=[bundle.spine_item.index],
                blocks=list(blocks[:first_idx]),
                is_chapter_candidate=False,
            )
        )

    for pos, (pt, start) in enumerate(ordered):
        end = ordered[pos + 1][1] if pos + 1 < len(ordered) else len(blocks)
        chunk = blocks[start:end]
        title = _sanitize_section_title(pt.label) or (pt.label.strip() if pt.label else None)
        kind = _kind_from_title(title) if title else StructuralKind.CHAPTER
        body_chars = _body_char_count(chunk)
        min_chars = (
            _MIN_ANCHOR_SPLIT_BODY_CHARS
            if _is_strong_chapter_label(title)
            else _MIN_ANCHOR_SPLIT_BODY_CHARS_UNLABELED
        )
        is_ch = body_chars >= min_chars
        pieces.append(
            RawSectionDraft(
                index=0,
                title=title,
                kind=kind if is_ch else StructuralKind.NEUTRAL,
                confidence=_ANCHOR_SPLIT_CONFIDENCE if is_ch else 0.4,
                boundary_reason="anchor_split",
                source_hrefs=[bundle.spine_item.href],
                spine_indices=[bundle.spine_item.index],
                blocks=list(chunk),
                chapter_title=title if is_ch else None,
                is_chapter_candidate=is_ch,
            )
        )
    return pieces


def _split_documents(
    bundles: list[_DocBundle],
    warnings: list[str],
    nav_by_href: dict[str, list[NavPoint]],
) -> list[RawSectionDraft]:
    """Split each document into one or more section drafts at chapter headings."""
    pieces: list[RawSectionDraft] = []
    for bundle in bundles:
        blocks = list(bundle.extraction.blocks)
        license_tail: list[ExtractedBlock] | None = None

        # Project Gutenberg often appends the full license to the last chapter
        # file and also lists the license in nav for the same href. Never mark
        # the whole document back-matter when literary body precedes the license.
        license_at = _gutenberg_license_block_index(blocks)
        if license_at is not None and license_at > 0:
            license_tail = blocks[license_at:]
            blocks = blocks[:license_at]
            warnings.append(
                f"Split Project Gutenberg license tail from {bundle.spine_item.href} "
                f"at block {license_at}"
            )
        elif license_at == 0 or _nav_signals_license_only(bundle):
            # Entire document is the license / PG footer.
            pieces.append(
                RawSectionDraft(
                    index=0,
                    title=(
                        next(
                            (
                                t
                                for t in bundle.nav_titles
                                if t and _is_gutenberg_license_only_title(t)
                            ),
                            None,
                        )
                        or (
                            bundle.extraction.title_hint
                            if _is_gutenberg_license_only_title(bundle.extraction.title_hint)
                            else None
                        )
                        or "Project Gutenberg License"
                    ),
                    kind=StructuralKind.BACK_MATTER,
                    confidence=0.9,
                    boundary_reason="spine_document_back_matter",
                    source_hrefs=[bundle.spine_item.href],
                    spine_indices=[bundle.spine_item.index],
                    blocks=list(bundle.extraction.blocks),
                    is_chapter_candidate=False,
                )
            )
            continue

        if _is_toc_like_document(bundle):
            title = next(
                (t for t in bundle.nav_titles if t and _TOC_TITLE_RE.match(t.strip())),
                "Contents",
            )
            pieces.append(
                RawSectionDraft(
                    index=0,
                    title=title,
                    kind=StructuralKind.FRONT_MATTER,
                    confidence=0.85,
                    boundary_reason="toc_document_not_split",
                    source_hrefs=[bundle.spine_item.href],
                    spine_indices=[bundle.spine_item.index],
                    blocks=list(blocks),
                    is_chapter_candidate=False,
                )
            )
            warnings.append(
                f"Treated {bundle.spine_item.href} as table-of-contents "
                "(not splitting into empty chapter stubs)"
            )
            if license_tail:
                pieces.append(
                    RawSectionDraft(
                        index=0,
                        title="Project Gutenberg License",
                        kind=StructuralKind.BACK_MATTER,
                        confidence=0.9,
                        boundary_reason="spine_document_back_matter",
                        source_hrefs=[bundle.spine_item.href],
                        spine_indices=[bundle.spine_item.index],
                        blocks=list(license_tail),
                        is_chapter_candidate=False,
                    )
                )
            continue

        if not blocks:
            pieces.append(
                RawSectionDraft(
                    index=0,
                    title=_best_nav_title(bundle.nav_titles),
                    kind=StructuralKind.NEUTRAL,
                    confidence=0.3,
                    boundary_reason="empty_document",
                    source_hrefs=[bundle.spine_item.href],
                    spine_indices=[bundle.spine_item.index],
                    blocks=[],
                )
            )
            if license_tail:
                pieces.append(
                    RawSectionDraft(
                        index=0,
                        title="Project Gutenberg License",
                        kind=StructuralKind.BACK_MATTER,
                        confidence=0.9,
                        boundary_reason="spine_document_back_matter",
                        source_hrefs=[bundle.spine_item.href],
                        spine_indices=[bundle.spine_item.index],
                        blocks=list(license_tail),
                        is_chapter_candidate=False,
                    )
                )
            continue

        # Work on a shallow copy of the bundle whose blocks are the literary portion.
        # Prefer non-license nav titles. If every nav title for this href is a
        # license label (common when PG lists the license under the same file as
        # the essay), do NOT fall back to those labels — that would title the
        # literary body as "THE FULL PROJECT GUTENBERG LICENSE" and mark it
        # back_matter, excluding the entire essay from analysis.
        literary_nav = [
            t
            for t in bundle.nav_titles
            if t and not _is_gutenberg_license_only_title(t)
        ]
        work = _DocBundle(
            spine_item=bundle.spine_item,
            extraction=dc_replace(bundle.extraction, blocks=blocks),
            nav_titles=literary_nav,
        )

        literary_pieces = _split_one_document(work, warnings, nav_by_href)
        pieces.extend(literary_pieces)

        if license_tail:
            pieces.append(
                RawSectionDraft(
                    index=0,
                    title="Project Gutenberg License",
                    kind=StructuralKind.BACK_MATTER,
                    confidence=0.9,
                    boundary_reason="spine_document_back_matter",
                    source_hrefs=[bundle.spine_item.href],
                    spine_indices=[bundle.spine_item.index],
                    blocks=list(license_tail),
                    is_chapter_candidate=False,
                )
            )

    return pieces


def _split_one_document(
    bundle: _DocBundle,
    warnings: list[str],
    nav_by_href: dict[str, list[NavPoint]],
) -> list[RawSectionDraft]:
    """Split a single (already license-trimmed) document into section drafts."""
    pieces: list[RawSectionDraft] = []
    blocks = bundle.extraction.blocks

    anchor_pieces = _anchor_split_pieces(bundle, nav_by_href)
    if anchor_pieces is not None:
        pieces.extend(anchor_pieces)
        warnings.append(
            f"Split {bundle.spine_item.href} into {len(anchor_pieces)} "
            "anchor-based sections"
        )
        return pieces

    # Find chapter-heading split points.
    split_indices = [i for i, b in enumerate(blocks) if _is_chapter_heading(b)]

    if not split_indices:
        # Single piece for this file.
        title = _best_nav_title(bundle.nav_titles)
        kind = _kind_from_title(title) if title else StructuralKind.NEUTRAL
        body_chars = _body_char_count(blocks)
        if kind in {StructuralKind.FRONT_MATTER, StructuralKind.BACK_MATTER}:
            is_ch = False
            conf = 0.7
            reason = (
                "spine_document_front_matter"
                if kind == StructuralKind.FRONT_MATTER
                else "spine_document_back_matter"
            )
        elif kind in _CHAPTER_KINDS and title is not None and body_chars >= _MIN_CHAPTER_BODY_CHARS:
            is_ch = True
            conf = (
                _NAV_BODY_RICH_CONFIDENCE
                if body_chars >= _NAV_BODY_RICH_CHARS
                else 0.55
            )
            # Bare "1"/"II"/ALL-CAPS nav labels are strong chapter signals.
            if title and _label_looks_like_chapter(title):
                conf = max(conf, 0.7)
            reason = "spine_document_with_nav_title"
        elif kind in _CHAPTER_KINDS and title is not None:
            # Title-only / near-empty nav target — do not promote to chapter.
            is_ch = False
            kind = StructuralKind.NEUTRAL
            conf = 0.4
            reason = "heading_only_toc_stub"
        else:
            is_ch = False
            conf = 0.45
            reason = (
                "spine_document_no_internal_heading"
                if not title
                else "spine_document_with_nav_title"
            )
            if kind not in {
                StructuralKind.FRONT_MATTER,
                StructuralKind.BACK_MATTER,
                StructuralKind.APPENDIX,
                StructuralKind.PART,
            }:
                kind = StructuralKind.NEUTRAL
        pieces.append(
            RawSectionDraft(
                index=0,
                title=title,
                kind=kind,
                confidence=conf,
                boundary_reason=reason,
                source_hrefs=[bundle.spine_item.href],
                spine_indices=[bundle.spine_item.index],
                blocks=list(blocks),
                chapter_title=title if is_ch else None,
                is_chapter_candidate=is_ch,
            )
        )
        return pieces

    # Leading content before first chapter heading → front matter / neutral.
    if split_indices[0] > 0:
        lead = blocks[: split_indices[0]]
        pieces.append(
            RawSectionDraft(
                index=0,
                title=None,
                kind=StructuralKind.FRONT_MATTER
                if bundle.spine_item.index == 0
                else StructuralKind.NEUTRAL,
                confidence=0.5,
                boundary_reason="content_before_first_chapter_heading",
                source_hrefs=[bundle.spine_item.href],
                spine_indices=[bundle.spine_item.index],
                blocks=list(lead),
                is_chapter_candidate=False,
            )
        )
        warnings.append(
            f"Split leading content before chapter heading in {bundle.spine_item.href}"
        )

    for pos, start in enumerate(split_indices):
        end = split_indices[pos + 1] if pos + 1 < len(split_indices) else len(blocks)
        chunk = blocks[start:end]
        heading = chunk[0]
        raw_heading = heading.text.strip()
        title = _sanitize_section_title(raw_heading)
        if title is None and heading.kind == "heading" and len(raw_heading) <= 80:
            title = raw_heading
        kind = _kind_from_title(title or raw_heading)
        # Prose mistaken for a heading must not become a chapter candidate.
        if title is None and not (
            _CHAPTER_HEADING_RE.match(raw_heading) or _looks_like_numbered_section(raw_heading)
        ):
            kind = StructuralKind.NEUTRAL
        body_chars = _body_char_count(chunk)
        is_ch = (
            kind in _CHAPTER_KINDS
            and body_chars >= _MIN_SPLIT_CHAPTER_BODY_CHARS
            and title is not None
        )
        if kind in _CHAPTER_KINDS and (
            body_chars < _MIN_SPLIT_CHAPTER_BODY_CHARS or title is None
        ):
            # Empty TOC stub or title-only fragment — keep for preservation,
            # but do not create an analysis chapter that steals the title.
            pieces.append(
                RawSectionDraft(
                    index=0,
                    title=title,
                    kind=StructuralKind.FRONT_MATTER,
                    confidence=0.4,
                    boundary_reason="heading_only_toc_stub",
                    source_hrefs=[bundle.spine_item.href],
                    spine_indices=[bundle.spine_item.index],
                    blocks=list(chunk),
                    chapter_title=None,
                    is_chapter_candidate=False,
                )
            )
            continue

        conf = 0.85 if title and _CHAPTER_HEADING_RE.match(title) else 0.7
        if is_ch and body_chars >= _NAV_BODY_RICH_CHARS:
            conf = max(conf, _NAV_BODY_RICH_CONFIDENCE)
        pieces.append(
            RawSectionDraft(
                index=0,
                title=title,
                kind=kind if is_ch else (
                    StructuralKind.NEUTRAL if kind == StructuralKind.CHAPTER else kind
                ),
                confidence=conf,
                boundary_reason="internal_heading_split",
                source_hrefs=[bundle.spine_item.href],
                spine_indices=[bundle.spine_item.index],
                blocks=list(chunk),
                chapter_title=title if is_ch else None,
                is_chapter_candidate=is_ch,
            )
        )

    if len(split_indices) > 1:
        warnings.append(
            f"Multiple chapters detected in single file {bundle.spine_item.href}"
        )

    return pieces


def _merge_continuations(
    pieces: list[RawSectionDraft],
    warnings: list[str],
) -> list[RawSectionDraft]:
    """Merge consecutive drafts that continue the same chapter across files."""
    if not pieces:
        return []

    merged: list[RawSectionDraft] = [pieces[0]]
    for piece in pieces[1:]:
        prev = merged[-1]
        should_merge = (
            prev.is_chapter_candidate
            and not piece.is_chapter_candidate
            and piece.kind == StructuralKind.NEUTRAL
            and piece.title is None
            and not any(_is_chapter_heading(b) for b in piece.blocks)
        )
        if should_merge:
            prev.blocks.extend(piece.blocks)
            for href in piece.source_hrefs:
                if href not in prev.source_hrefs:
                    prev.source_hrefs.append(href)
            for idx in piece.spine_indices:
                if idx not in prev.spine_indices:
                    prev.spine_indices.append(idx)
            prev.boundary_reason = "multi_file_chapter_continuation"
            prev.confidence = min(prev.confidence, 0.75)
            warnings.append(
                f"Merged continuation file(s) {piece.source_hrefs} into section '{prev.title}'"
            )
        else:
            merged.append(piece)
    return merged
