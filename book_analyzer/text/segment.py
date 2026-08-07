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

# Sentence boundary: terminal punctuation followed by whitespace and a capital
# or opening quote. Conservative — prefers under-segmentation over damage.
_SENTENCE_SPLIT_RE = re.compile(
    r'(?<=[.!?…])(?=["\'”’)\]]*)\s+(?=["\'“‘(\[]*[A-Z0-9“‘"])'
)

# Abbreviations / initials that should not trigger sentence splits when
# followed by a capital. Single-letter initials (``A. B. Crowne``) are included
# because the boundary regex would otherwise over-segment them.
_ABBREV_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|approx|Dept|Univ|Inc|Ltd|Co|"
    r"U\.S|U\.K|e\.g|i\.e|[A-Za-z])\.$",
    re.IGNORECASE,
)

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


def split_sentences(text: str) -> list[tuple[int, int, str]]:
    """Split *text* into sentences with character offsets.

    Returns ``(start, end, sentence_text)`` tuples. Falls back to a single
    sentence when no reliable boundary is found. Empty / whitespace-only input
    yields an empty list.
    """
    if not text or not text.strip():
        return []

    # Fast path: no terminal punctuation → one sentence.
    if not re.search(r"[.!?…]", text):
        return [(0, len(text), text)]

    parts: list[tuple[int, int, str]] = []
    start = 0
    for match in _SENTENCE_SPLIT_RE.finditer(text):
        candidate = text[start : match.start()]
        # Guard against abbreviation / initial false positives.
        lookback = text[max(0, match.start() - 20) : match.start()].rstrip()
        if _ABBREV_RE.search(lookback):
            continue
        if candidate.strip():
            parts.append((start, match.start(), candidate))
        # match.end() already points past the separating whitespace.
        start = match.end()

    remainder = text[start:]
    if remainder.strip():
        parts.append((start, len(text), remainder))
    elif not parts and text.strip():
        parts.append((0, len(text), text))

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
    for s_idx, (s_start, s_end, s_text) in enumerate(split_sentences(text)):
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
