"""Paragraph and sentence segmentation with stable IDs and character offsets."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from book_analyzer.models.identifiers import (
    content_hash,
    make_paragraph_id,
    make_sentence_id,
)
from book_analyzer.models.text_units import (
    CleaningDecision,
    Paragraph,
    Provenance,
    Sentence,
)
from book_analyzer.text.normalize import NormalizeOptions, normalize_text

logger = logging.getLogger(__name__)

# Sentence boundary: terminal punctuation, optional closing quotes/brackets
# (kept with the sentence that precedes them), then whitespace and a capital
# (including Latin-1 supplement accented capitals), digit, or opening quote.
# Conservative — prefers under-segmentation over damage. Group 1 captures the
# closing-quote run so callers can attach it to the *preceding* sentence
# instead of losing it in the separator.
_SENTENCE_SPLIT_RE = re.compile(
    r'(?<=[.!?…])(["\'”’)\]]*)\s+(?=["\'“‘(\[]*[A-ZÀ-ÖØ-Þ0-9“‘"])'
)

# Known abbreviations that should not trigger sentence splits when followed by
# a capital. Bare single letters are handled separately by ``_INITIAL_RE`` so
# that pronoun "I." is never mistaken for an initial.
_ABBREV_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|approx|Dept|Univ|Inc|Ltd|Co|"
    r"U\.S|U\.K|e\.g|i\.e)\.$",
    re.IGNORECASE,
)

# "p.m." / "a.m." (and their upper-case forms) never end a sentence.
_TIME_ABBREV_RE = re.compile(r"\b[ap]\.m\.$", re.IGNORECASE)

# Single-capital-letter initials ("A. B. Crowne"). ``I`` is excluded so the
# first-person pronoun ("…say I. All legs…") is never suppressed — a real
# initial run is virtually always followed by another initial or a surname,
# but the pronoun case is common enough (and costly enough to mis-merge) that
# we conservatively always split on it.
_INITIAL_RE = re.compile(r"(?<![A-Za-z])[A-HJ-Z]\.$")

# Paragraph split on blank lines or Unicode paragraph separators (U+2029).
_PARA_SPLIT_RE = re.compile(r"\n\s*\n+|\u2029+")


@dataclass
class SegmentContext:
    """Identifiers and provenance shared by units created during segmentation."""

    book_id: str
    section_id: str
    chapter_id: str | None
    provenance: Provenance
    normalize_options: NormalizeOptions | None = None


def split_paragraph_blocks(text: str) -> list[tuple[int, int, str]]:
    """Split *text* into paragraph blocks with absolute character offsets.

    Returns a list of ``(start, end, block_text)`` tuples. Offsets refer to
    the input string. Empty / whitespace-only blocks are omitted.
    """
    if not text or not text.strip():
        return []

    blocks: list[tuple[int, int, str]] = []
    last = 0
    for match in _PARA_SPLIT_RE.finditer(text):
        chunk = text[last : match.start()]
        block = _trim_block(chunk, last)
        if block is not None:
            blocks.append(block)
        last = match.end()

    block = _trim_block(text[last:], last)
    if block is not None:
        blocks.append(block)

    return blocks


def _trim_block(chunk: str, offset: int) -> tuple[int, int, str] | None:
    """Return ``(start, end, text)`` for a non-empty chunk, else ``None``.

    Trims leading/trailing newlines (and Unicode paragraph separators) from the
    chunk while preserving internal spacing and reporting offsets into the
    original string.
    """
    if not chunk or not chunk.strip():
        return None
    # Strip structural separators only; keep spaces/tabs that belong to the text.
    lead = len(chunk) - len(chunk.lstrip("\n\u2029"))
    trail = len(chunk) - len(chunk.rstrip("\n\u2029"))
    start = offset + lead
    end = offset + len(chunk) - trail
    if start >= end:
        return None
    body = chunk[lead : len(chunk) - trail if trail else len(chunk)]
    if not body.strip():
        return None
    return start, end, body


def _is_suppressed_boundary(lookback: str) -> bool:
    """True when *lookback* (text just before a candidate split) is an
    abbreviation, time marker, or single-letter initial rather than a real
    sentence-ending word."""
    return bool(
        _ABBREV_RE.search(lookback)
        or _TIME_ABBREV_RE.search(lookback)
        or _INITIAL_RE.search(lookback)
    )


def _split_poetry_lines(text: str) -> list[tuple[int, int, str]]:
    """Split *text* into one "sentence" per non-blank verse line.

    Used as a fallback for poetry blocks where terminal punctuation is sparse
    or absent, so an entire stanza doesn't collapse into one mega-sentence.
    """
    parts: list[tuple[int, int, str]] = []
    start = 0
    for match in re.finditer(r"\n", text):
        line = text[start : match.start()]
        if line.strip():
            parts.append((start, match.start(), line))
        start = match.end()
    tail = text[start:]
    if tail.strip():
        parts.append((start, len(text), tail))
    return parts


def split_sentences(text: str, *, is_poetry: bool = False) -> list[tuple[int, int, str]]:
    """Split *text* into sentences with character offsets.

    Returns ``(start, end, sentence_text)`` tuples. Falls back to a single
    sentence when no reliable boundary is found. Empty / whitespace-only input
    yields an empty list. When ``is_poetry`` is set, verse lines are used as
    a sentence-boundary fallback when terminal punctuation doesn't yield more
    than one segment (poetry often omits or sparsely uses terminal marks).
    """
    if not text or not text.strip():
        return []

    # Fast path: no terminal punctuation → one sentence, unless this is a
    # poetry block with multiple lines (verse lines stand in for sentences).
    if not re.search(r"[.!?…]", text):
        if is_poetry and "\n" in text:
            line_parts = _split_poetry_lines(text)
            if len(line_parts) > 1:
                return line_parts
        return [(0, len(text), text)]

    parts: list[tuple[int, int, str]] = []
    start = 0
    for match in _SENTENCE_SPLIT_RE.finditer(text):
        # Closing quotes/brackets (group 1) stay with the preceding sentence
        # rather than being swallowed by the whitespace separator.
        trailing_quotes = match.group(1) or ""
        prev_end = match.start() + len(trailing_quotes)
        candidate = text[start:prev_end]
        # Guard against abbreviation / initial false positives.
        lookback = text[max(0, match.start() - 20) : match.start()].rstrip()
        if _is_suppressed_boundary(lookback):
            continue
        if candidate.strip():
            parts.append((start, prev_end, candidate))
        # match.end() already points past the separating whitespace.
        start = match.end()

    remainder = text[start:]
    if remainder.strip():
        parts.append((start, len(text), remainder))
    elif not parts and text.strip():
        parts.append((0, len(text), text))

    if is_poetry and len(parts) <= 1 and "\n" in text:
        line_parts = _split_poetry_lines(text)
        if len(line_parts) > 1:
            return line_parts

    return parts


def segment_paragraph(
    text: str,
    *,
    index: int,
    ctx: SegmentContext,
    is_dialogue: bool = False,
    is_heading: bool = False,
    is_poetry: bool = False,
    heading_level: int | None = None,
    included_in_analysis: bool = True,
    char_start: int | None = None,
    char_end: int | None = None,
    extra_decisions: list[CleaningDecision] | None = None,
) -> Paragraph:
    """Build a :class:`Paragraph` with nested sentences and dual text layers."""
    para_id = make_paragraph_id(ctx.book_id, ctx.section_id, index)
    norm = normalize_text(text, ctx.normalize_options)
    decisions = list(extra_decisions or []) + list(norm.decisions)

    prov = ctx.provenance.model_copy(deep=True)
    if char_start is not None:
        prov.char_start = char_start
    if char_end is not None:
        prov.char_end = char_end
    prov.content_hash = content_hash(text)

    sentences: list[Sentence] = []
    for s_idx, (s_start, s_end, s_text) in enumerate(
        split_sentences(text, is_poetry=is_poetry)
    ):
        s_norm = normalize_text(s_text, ctx.normalize_options)
        s_prov = prov.model_copy(deep=True)
        if char_start is not None:
            s_prov.char_start = char_start + s_start
            s_prov.char_end = char_start + s_end
        else:
            s_prov.char_start = s_start
            s_prov.char_end = s_end
        s_prov.content_hash = content_hash(s_text)

        sentences.append(
            Sentence(
                sentence_id=make_sentence_id(para_id, s_idx),
                paragraph_id=para_id,
                book_id=ctx.book_id,
                section_id=ctx.section_id,
                chapter_id=ctx.chapter_id,
                index=s_idx,
                text_preserved=s_text,
                text_normalized=s_norm.optional_normalized(),
                char_start=s_prov.char_start,
                char_end=s_prov.char_end,
                content_hash=s_prov.content_hash or content_hash(s_text),
                included_in_analysis=included_in_analysis,
                cleaning_decisions=list(s_norm.decisions),
                provenance=s_prov,
            )
        )

    return Paragraph(
        paragraph_id=para_id,
        book_id=ctx.book_id,
        section_id=ctx.section_id,
        chapter_id=ctx.chapter_id,
        index=index,
        text_preserved=text,
        text_normalized=norm.optional_normalized(),
        char_start=char_start,
        char_end=char_end,
        content_hash=content_hash(text),
        included_in_analysis=included_in_analysis,
        is_dialogue=is_dialogue,
        is_heading=is_heading,
        is_poetry=is_poetry,
        heading_level=heading_level,
        cleaning_decisions=decisions,
        provenance=prov,
        sentences=sentences,
    )


def segment_text_into_paragraphs(text: str, ctx: SegmentContext) -> list[Paragraph]:
    """Segment a section body into paragraphs with stable IDs and offsets."""
    paragraphs: list[Paragraph] = []
    for idx, (start, end, block) in enumerate(split_paragraph_blocks(text)):
        paragraphs.append(
            segment_paragraph(
                block,
                index=idx,
                ctx=ctx,
                char_start=start,
                char_end=end,
            )
        )
    logger.debug(
        "Segmented section %s into %d paragraphs / %d sentences",
        ctx.section_id,
        len(paragraphs),
        sum(len(p.sentences) for p in paragraphs),
    )
    return paragraphs
