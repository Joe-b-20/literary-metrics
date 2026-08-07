"""Boilerplate and structural-label classification.

Detects title pages, copyright, TOC, dedications, acknowledgments, running
headers/footers, indexes, and similar material. Content is never destroyed —
only classified so the analysis layer can exclude it while preservation retains it.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from book_analyzer.models.text_units import BoilerplateLabel, StructuralKind

logger = logging.getLogger(__name__)

# American + British spellings: acknowledgment(s) / acknowledgement(s)
_ACK_WORD = r"acknowledg(?:e)?ments?"

_CHAPTER_HEADING_PATTERN = re.compile(
    r"^\s*chapter\s+(?:[0-9ivxlcdm]+|one|two|three|four|five|six|seven|"
    r"eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
    r"seventeen|eighteen|nineteen|twenty)\b",
    re.IGNORECASE,
)
_SCENE_BREAK_PATTERN = re.compile(r"^[\s*•·✽＊※✦✧#\-—–_]{1,20}$")

_PATTERNS: list[tuple[BoilerplateLabel, re.Pattern[str], float]] = [
    (
        BoilerplateLabel.COPYRIGHT,
        re.compile(
            r"(copyright\s*©|\(c\)\s*\d{4}|all\s+rights\s+reserved|"
            r"isbn(?:[-\s:]?\d|[:\s]+titlepage)|"
            r"published\s+by|library\s+of\s+congress|"
            r"project\s+gutenberg|"
            r"gutenberg\.org|"
            r"terms\s+of\s+(?:the\s+)?(?:project\s+gutenberg|use)|"
            r"this\s+ebook\s+is\s+for\s+the\s+use\s+of\s+anyone|"
            r"public\s+domain)",
            re.IGNORECASE,
        ),
        0.85,
    ),
    (
        BoilerplateLabel.TABLE_OF_CONTENTS,
        re.compile(
            # Standalone TOC heading, or chapter line with dot leaders / page num.
            # Avoid narrative like "Chapter 3 ended on page 12".
            r"^\s*(table\s+of\s+contents|contents)\s*$|"
            r"^\s*chapter\s+\d+\b[\s.·…\u2022]{2,}\d+\s*$",
            re.IGNORECASE | re.MULTILINE,
        ),
        0.88,
    ),
    (
        BoilerplateLabel.DEDICATION,
        # Require a capitalized dedicatee name (case-sensitive letter) so
        # prose like "For many years…" is not treated as a dedication.
        re.compile(
            r"^\s*(?i:dedication)\s*$|"
            r"^\s*(?i:for)\s+(?-i:[A-Z][\w'\-]*(?:\s+(?:and\s+)?[A-Z][\w'\-]*){0,4})\s*$",
            re.MULTILINE,
        ),
        0.65,
    ),
    (
        BoilerplateLabel.ACKNOWLEDGMENTS,
        re.compile(rf"\b{_ACK_WORD}\b", re.IGNORECASE),
        0.8,
    ),
    (
        BoilerplateLabel.INDEX,
        re.compile(r"^\s*index\s*$", re.IGNORECASE | re.MULTILINE),
        0.75,
    ),
    (
        BoilerplateLabel.ENDNOTES,
        re.compile(
            r"^\s*(notes|endnotes|footnotes)\s*$",
            re.IGNORECASE | re.MULTILINE,
        ),
        0.75,
    ),
    (
        BoilerplateLabel.THE_END,
        re.compile(r"^\s*(the\s+end|fin\.?|finis)\s*$", re.IGNORECASE),
        0.9,
    ),
    (
        BoilerplateLabel.PUBLISHER_AD,
        re.compile(
            r"(also\s+by(?:\s+[A-Z][\w\'\-\.]+)*|"
            r"other\s+titles(?:\s+by)?|"
            r"buy\s+the\s+book|"
            r"about\s+the\s+author|"
            r"what.?s\s+next\s+on\s+your\s+reading\s+list|"
            r"advertisement|"
            r"order\s+now|"
            r"visit\s+www\.|"
            r"www\.\w+\.\w+|"
            r"#\s*include\b|"
            r"include\s+virtual|"
            r"ga-books)",
            re.IGNORECASE,
        ),
        0.85,
    ),
    (
        BoilerplateLabel.TITLE_PAGE,
        re.compile(
            r"(isbn\s*:\s*titlepage|titlepage_image|open_to_titlepage|"
            r"^\s*title\s*page\s*$)",
            re.IGNORECASE | re.MULTILINE,
        ),
        0.9,
    ),
    (
        BoilerplateLabel.EPIGRAPH,
        re.compile(r"\bepigraph\b", re.IGNORECASE),
        0.6,
    ),
    (
        BoilerplateLabel.CHAPTER_HEADING,
        _CHAPTER_HEADING_PATTERN,
        0.8,
    ),
    (
        BoilerplateLabel.SCENE_BREAK,
        _SCENE_BREAK_PATTERN,
        0.9,
    ),
]

# Labels that must never enter literary analysis, even at lower confidence.
_ALWAYS_EXCLUDE = {
    BoilerplateLabel.TITLE_PAGE,
    BoilerplateLabel.COPYRIGHT,
    BoilerplateLabel.TABLE_OF_CONTENTS,
    BoilerplateLabel.DEDICATION,
    BoilerplateLabel.ACKNOWLEDGMENTS,
    BoilerplateLabel.RUNNING_HEADER,
    BoilerplateLabel.RUNNING_FOOTER,
    BoilerplateLabel.THE_END,
    BoilerplateLabel.PUBLISHER_AD,
    BoilerplateLabel.INDEX,
    BoilerplateLabel.ENDNOTES,
    BoilerplateLabel.SCENE_BREAK,
}

_TITLE_PAGE_HINTS = re.compile(
    r"^\s*(a\s+novel|by\s+[A-Z]|translated\s+by)\b",
    re.IGNORECASE | re.MULTILINE,
)

_SHORT_JUNK_TITLES = re.compile(
    rf"^\s*(title\s*page|copyright|contents|table\s+of\s+contents|"
    rf"dedication|{_ACK_WORD}|about\s+the\s+author|also\s+by|"
    rf"buy\s+the\s+book|footnotes?|endnotes?|notes|index|"
    rf"the\s+end|fin\.?|finis)\s*$",
    re.IGNORECASE,
)


@dataclass
class ClassificationResult:
    """Result of classifying a text span."""

    label: BoilerplateLabel
    confidence: float
    reason: str
    include_in_analysis: bool


def classify_text(
    text: str,
    *,
    title: str | None = None,
    structural_kind: StructuralKind | None = None,
    is_heading: bool = False,
    position_ratio: float | None = None,
    repeated_header_texts: set[str] | None = None,
) -> ClassificationResult:
    """Classify a text span without removing it.

    Parameters
    ----------
    text:
        Preserved text of the span.
    title:
        Optional section title.
    structural_kind:
        Kind assigned during structural reconstruction.
    is_heading:
        Whether the span is a heading block.
    position_ratio:
        Approximate location in the book in ``[0, 1]``.
    repeated_header_texts:
        Set of strings observed as repeated headers/footers across documents.
    """
    stripped = (text or "").strip()
    if not stripped:
        return ClassificationResult(
            label=BoilerplateLabel.NONE,
            confidence=1.0,
            reason="empty",
            include_in_analysis=False,
        )

    if repeated_header_texts and stripped in repeated_header_texts:
        # Short repeated lines → running header/footer.
        label = (
            BoilerplateLabel.RUNNING_HEADER
            if (position_ratio is not None and position_ratio < 0.5)
            else BoilerplateLabel.RUNNING_FOOTER
        )
        return ClassificationResult(
            label=label,
            confidence=0.8,
            reason="repeated_across_documents",
            include_in_analysis=False,
        )

    # Exact short junk titles (common as standalone paragraphs / headings).
    if len(stripped) < 80 and _SHORT_JUNK_TITLES.match(stripped):
        label = _label_for_short_title(stripped)
        return ClassificationResult(
            label=label,
            confidence=0.95,
            reason=f"short_junk_title:{label.value}",
            include_in_analysis=False,
        )

    if structural_kind == StructuralKind.FRONT_MATTER:
        # Refine front matter.
        for label, pattern, conf in _PATTERNS:
            if label in {
                BoilerplateLabel.COPYRIGHT,
                BoilerplateLabel.TABLE_OF_CONTENTS,
                BoilerplateLabel.DEDICATION,
                BoilerplateLabel.ACKNOWLEDGMENTS,
                BoilerplateLabel.TITLE_PAGE,
            } and pattern.search(stripped):
                return ClassificationResult(
                    label=label,
                    confidence=conf,
                    reason=f"front_matter_plus_pattern:{label.value}",
                    include_in_analysis=False,
                )
        if _looks_like_title_page(stripped, title):
            return ClassificationResult(
                label=BoilerplateLabel.TITLE_PAGE,
                confidence=0.7,
                reason="front_matter_title_page_heuristic",
                include_in_analysis=False,
            )
        # Default: front-matter sections stay out of literary analysis.
        return ClassificationResult(
            label=BoilerplateLabel.UNCERTAIN,
            confidence=0.55,
            reason="front_matter_default_exclude",
            include_in_analysis=False,
        )

    if structural_kind == StructuralKind.BACK_MATTER:
        for label, pattern, conf in _PATTERNS:
            if label in {
                BoilerplateLabel.INDEX,
                BoilerplateLabel.ENDNOTES,
                BoilerplateLabel.PUBLISHER_AD,
                BoilerplateLabel.THE_END,
                BoilerplateLabel.ACKNOWLEDGMENTS,
                BoilerplateLabel.COPYRIGHT,
            } and pattern.search(stripped):
                return ClassificationResult(
                    label=label,
                    confidence=conf,
                    reason=f"back_matter_plus_pattern:{label.value}",
                    include_in_analysis=False,
                )
        return ClassificationResult(
            label=BoilerplateLabel.UNCERTAIN,
            confidence=0.55,
            reason="back_matter_default_exclude",
            include_in_analysis=False,
        )

    if is_heading and _CHAPTER_HEADING_PATTERN.match(stripped):
        return ClassificationResult(
            label=BoilerplateLabel.CHAPTER_HEADING,
            confidence=0.85,
            reason="heading_chapter_pattern",
            include_in_analysis=True,  # headings remain for structure; analysis may skip
        )

    if len(stripped) < 40 and _SCENE_BREAK_PATTERN.match(stripped):
        return ClassificationResult(
            label=BoilerplateLabel.SCENE_BREAK,
            confidence=0.9,
            reason="scene_break_pattern",
            include_in_analysis=False,
        )

    best: ClassificationResult | None = None
    for label, pattern, conf in _PATTERNS:
        if not pattern.search(stripped):
            continue
        # Bare "Chapter N …" in long prose is narrative, not a heading label.
        if label == BoilerplateLabel.CHAPTER_HEADING and len(stripped) > 80:
            continue
        if label == BoilerplateLabel.TABLE_OF_CONTENTS and len(stripped) > 120:
            continue
        include = label not in _ALWAYS_EXCLUDE and label in {
            BoilerplateLabel.CHAPTER_HEADING,
            BoilerplateLabel.EPIGRAPH,
            BoilerplateLabel.NONE,
            BoilerplateLabel.UNCERTAIN,
        }
        candidate = ClassificationResult(
            label=label,
            confidence=conf,
            reason=f"pattern:{label.value}",
            include_in_analysis=include,
        )
        if best is None or candidate.confidence > best.confidence:
            best = candidate

    if best and best.label in _ALWAYS_EXCLUDE:
        best.include_in_analysis = False
        if best.confidence >= 0.65:
            return best

    if best and best.confidence >= 0.7:
        if best.label in _ALWAYS_EXCLUDE:
            best.include_in_analysis = False
        return best

    # Title-page heuristic for very short early sections.
    if position_ratio is not None and position_ratio < 0.05 and len(stripped) < 500:
        if _looks_like_title_page(stripped, title):
            return ClassificationResult(
                label=BoilerplateLabel.TITLE_PAGE,
                confidence=0.6,
                reason="early_short_title_page_heuristic",
                include_in_analysis=False,
            )

    if best:
        if best.label in _ALWAYS_EXCLUDE:
            best.include_in_analysis = False
            best.reason = "low_confidence_exclude_" + best.reason
            return best
        best.label = BoilerplateLabel.UNCERTAIN
        best.include_in_analysis = True
        best.reason = "low_confidence_" + best.reason
        return best

    return ClassificationResult(
        label=BoilerplateLabel.NONE,
        confidence=1.0,
        reason="no_boilerplate_detected",
        include_in_analysis=True,
    )


def _label_for_short_title(text: str) -> BoilerplateLabel:
    t = text.strip().lower()
    if "title" in t and "page" in t:
        return BoilerplateLabel.TITLE_PAGE
    if "copyright" in t:
        return BoilerplateLabel.COPYRIGHT
    if "content" in t:
        return BoilerplateLabel.TABLE_OF_CONTENTS
    if "dedication" in t or t.startswith("for "):
        return BoilerplateLabel.DEDICATION
    if "acknowledg" in t:
        return BoilerplateLabel.ACKNOWLEDGMENTS
    if "about the author" in t or "also by" in t or "buy the book" in t:
        return BoilerplateLabel.PUBLISHER_AD
    if t in {"notes", "endnotes", "footnotes"} or t.endswith("notes"):
        return BoilerplateLabel.ENDNOTES
    if t == "index":
        return BoilerplateLabel.INDEX
    if t in {"the end", "fin", "finis", "fin."}:
        return BoilerplateLabel.THE_END
    return BoilerplateLabel.UNCERTAIN


def _looks_like_title_page(text: str, title: str | None) -> bool:
    if title and title.strip().lower() in text.lower() and len(text) < 800:
        return True
    if re.search(r"isbn\s*:\s*titlepage|titlepage_image", text, re.IGNORECASE):
        return True
    return bool(_TITLE_PAGE_HINTS.search(text)) and len(text) < 800


def detect_repeated_headers(document_texts: list[list[str]], *, min_repeats: int = 3) -> set[str]:
    """Identify short lines that repeat across many documents (headers/footers)."""
    counts: dict[str, int] = {}
    for lines in document_texts:
        seen_in_doc: set[str] = set()
        for line in lines:
            s = line.strip()
            if not s or len(s) > 80:
                continue
            # Skip chapter-like lines — real headings can recur as nav crumbs
            # but must not be stripped as running headers.
            if _CHAPTER_HEADING_PATTERN.match(s):
                continue
            if s in seen_in_doc:
                continue
            seen_in_doc.add(s)
            counts[s] = counts.get(s, 0) + 1
    return {text for text, n in counts.items() if n >= min_repeats}


def should_exclude_from_analysis(label: BoilerplateLabel) -> bool:
    """Return True when the label typically should not enter literary analysis."""
    return label in _ALWAYS_EXCLUDE
