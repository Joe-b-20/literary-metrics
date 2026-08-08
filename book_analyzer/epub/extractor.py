"""Main EPUB extraction pipeline.

Combines discovery validation, package parsing, HTML extraction, structural
reconstruction, boilerplate classification, normalization, and segmentation
into a single :class:`~book_analyzer.models.text_units.Book` with both
source-preservation and analysis layers.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from book_analyzer.epub import boilerplate as bp
from book_analyzer.epub.html_extract import ExtractedBlock, HtmlExtractionResult, extract_xhtml_text
from book_analyzer.epub.parser import ParsedEpub, SpineItem, parse_epub
from book_analyzer.epub.structure import (
    RawSectionDraft,
    _sanitize_section_title,
    reconstruct_structure,
)
from book_analyzer.epub.validator import ValidationResult, validate_epub
from book_analyzer.models.identifiers import (
    content_hash,
    file_hash,
    make_book_id,
    make_chapter_id,
    make_excluded_id,
    make_run_id,
    make_section_id,
)
from book_analyzer.models.metadata import BookMetadata, MetadataValue
from book_analyzer.models.text_units import (
    BoilerplateLabel,
    Book,
    Chapter,
    CleaningDecision,
    ExcludedSegment,
    ExtractionWarning,
    ImageMeta,
    Paragraph,
    Provenance,
    Section,
    StructuralKind,
)
from book_analyzer.text.language import detect_language
from book_analyzer.text.normalize import NormalizeOptions, normalize_text
from book_analyzer.text.segment import SegmentContext, segment_paragraph

logger = logging.getLogger(__name__)

# Separator used to join paragraph ``text_preserved`` into a section's joined
# text (see ``_blocks_to_paragraphs`` and ``extract_book``). Shared as a
# constant so the running character cursor used for absolute paragraph/
# sentence offsets always agrees with the actual join.
_PARAGRAPH_JOIN_SEP = "\n\n"


@dataclass
class ExtractorConfig:
    """Configuration knobs for EPUB extraction."""

    normalize_options: NormalizeOptions = field(default_factory=NormalizeOptions)
    include_non_linear_spine: bool = False
    min_chapter_confidence: float = 0.65
    classify_boilerplate: bool = True
    # Source text is never destroyed. These flags control analysis exclusion /
    # excluded-segment marking for structural front/back matter (see SegmentationConfig).
    keep_front_matter: bool = True
    keep_back_matter: bool = True


@dataclass
class ExtractedBook:
    """Pipeline result wrapping the canonical :class:`Book` plus audit info."""

    book: Book
    validation: ValidationResult
    parsed: ParsedEpub | None = None
    success: bool = True
    error: str | None = None

    @property
    def book_id(self) -> str:
        return self.book.book_id

    @property
    def preserved_text(self) -> str:
        return self.book.text_preserved

    @property
    def normalized_text(self) -> str | None:
        return self.book.text_normalized


class EpubExtractionError(Exception):
    """Raised when extraction cannot produce a usable Book."""

    def __init__(self, message: str, *, validation: ValidationResult | None = None):
        super().__init__(message)
        self.validation = validation


def extract_book(
    path: Path | str,
    *,
    run_id: str | None = None,
    config: ExtractorConfig | None = None,
    book_id: str | None = None,
) -> ExtractedBook:
    """Extract a single EPUB into preserved + analysis layers.

    Parameters
    ----------
    path:
        Path to the ``.epub`` file.
    run_id:
        Optional run identifier; a new one is generated when omitted.
    config:
        Extraction behaviour controls.
    book_id:
        Optional stable book identifier. When provided, all section / paragraph /
        sentence IDs are minted under this prefix (so they match the pipeline job
        id). When omitted, an id is derived from path + content hash + title.

    Returns
    -------
    ExtractedBook
        Always returned when validation/parsing can proceed far enough to
        record failure details. Check ``success`` / ``error``.

    Notes
    -----
    A failed book does not raise by default — callers processing a corpus
    should inspect ``ExtractedBook.success``. Use :func:`extract_book_or_raise`
    when a hard failure is preferred.
    """
    cfg = config or ExtractorConfig()
    epub_path = Path(path).resolve()
    run = run_id or make_run_id()

    validation = validate_epub(epub_path)
    if not validation.ok:
        err = "; ".join(i.message for i in validation.errors) or "Validation failed"
        logger.error("Cannot extract %s: %s", epub_path.name, err)
        empty = _empty_book(epub_path, run, validation)
        return ExtractedBook(
            book=empty,
            validation=validation,
            success=False,
            error=err,
        )

    try:
        parsed = parse_epub(epub_path)
        source_digest = file_hash(epub_path)
        metadata = _build_metadata(epub_path, parsed, source_digest)
        if book_id:
            metadata.book_id = book_id
        book_id = metadata.book_id

        documents = _extract_spine_documents(parsed, cfg)
        structure = reconstruct_structure(parsed, documents)

        repeated_headers = _collect_repeated_headers(documents)

        sections: list[Section] = []
        chapters: list[Chapter] = []
        excluded: list[ExcludedSegment] = []
        warnings: list[ExtractionWarning] = [
            ExtractionWarning(code="parse_warning", message=w, severity="warning")
            for w in parsed.warnings
        ]
        for w in structure.warnings:
            warnings.append(
                ExtractionWarning(code="structure_warning", message=w, severity="warning")
            )
        for issue in validation.warnings:
            warnings.append(
                ExtractionWarning(
                    code=issue.code,
                    message=issue.message,
                    severity=issue.severity,
                )
            )

        chapter_counter = 0
        excl_counter = 0
        total_sections = max(len(structure.sections), 1)

        for draft in structure.sections:
            section_id = make_section_id(book_id, draft.index)
            chapter_id: str | None = None

            assign_chapter = (
                draft.is_chapter_candidate
                and draft.confidence >= cfg.min_chapter_confidence
                and draft.kind
                not in {
                    StructuralKind.NEUTRAL,
                    StructuralKind.FRONT_MATTER,
                    StructuralKind.BACK_MATTER,
                    StructuralKind.UNKNOWN,
                    StructuralKind.PART,
                    # Prefaces/intros stay as sections — not analysis chapters.
                    StructuralKind.INTRODUCTION,
                    StructuralKind.AFTERWORD,
                }
            )
            if assign_chapter:
                chapter_id = make_chapter_id(book_id, chapter_counter)
                chapter_counter += 1

            position_ratio = draft.index / total_sections
            paragraphs, section_excluded, excl_counter = _blocks_to_paragraphs(
                draft=draft,
                book_id=book_id,
                section_id=section_id,
                chapter_id=chapter_id,
                epub_path=epub_path,
                cfg=cfg,
                repeated_headers=repeated_headers,
                position_ratio=position_ratio,
                excl_counter=excl_counter,
            )
            excluded.extend(section_excluded)

            preserved_parts = [p.text_preserved for p in paragraphs]
            text_preserved = _PARAGRAPH_JOIN_SEP.join(preserved_parts)
            norm = normalize_text(text_preserved, cfg.normalize_options)

            offset_issue = _check_paragraph_offsets(section_id, text_preserved, paragraphs)
            if offset_issue:
                warnings.append(
                    ExtractionWarning(
                        code="paragraph_offset_mismatch",
                        message=offset_issue,
                        severity="warning",
                        details={"section_id": section_id},
                    )
                )

            primary_href = draft.source_hrefs[0] if draft.source_hrefs else None
            primary_spine = draft.spine_indices[0] if draft.spine_indices else None
            prov = Provenance(
                source_epub=str(epub_path),
                source_href=primary_href,
                spine_index=primary_spine,
                content_hash=content_hash(text_preserved) if text_preserved else None,
            )

            section = Section(
                section_id=section_id,
                book_id=book_id,
                index=draft.index,
                title=draft.title,
                kind=draft.kind,
                chapter_id=chapter_id,
                confidence=draft.confidence,
                boundary_reason=draft.boundary_reason,
                text_preserved=text_preserved,
                text_normalized=norm.optional_normalized(),
                content_hash=content_hash(text_preserved) if text_preserved else "",
                # Front/back matter is retained in source but excluded from analysis.
                included_in_analysis=(
                    False
                    if draft.kind in {StructuralKind.FRONT_MATTER, StructuralKind.BACK_MATTER}
                    else any(p.included_in_analysis for p in paragraphs)
                ),
                source_hrefs=list(draft.source_hrefs),
                spine_indices=list(draft.spine_indices),
                cleaning_decisions=list(norm.decisions),
                provenance=prov,
                paragraphs=paragraphs,
            )
            sections.append(section)

            if chapter_id is not None:
                raw_title = draft.chapter_title or draft.title
                clean_title = _sanitize_section_title(raw_title)
                chapters.append(
                    Chapter(
                        chapter_id=chapter_id,
                        book_id=book_id,
                        index=chapter_counter - 1,
                        title=clean_title,
                        kind=draft.kind,
                        confidence=draft.confidence,
                        boundary_reason=draft.boundary_reason,
                        section_ids=[section_id],
                        text_preserved=text_preserved,
                        text_normalized=norm.optional_normalized(),
                        content_hash=section.content_hash,
                        included_in_analysis=section.included_in_analysis,
                        provenance=prov,
                    )
                )

        book_preserved = "\n\n".join(s.text_preserved for s in sections if s.text_preserved)
        book_norm = normalize_text(book_preserved, cfg.normalize_options)

        # Detect language on the analysis-ready text so downstream English-only
        # analyses (VADER, emotion, readability) can gate correctly.
        lang_result = detect_language(book_norm.optional_normalized() or book_preserved)
        for field_name, value in lang_result.to_metadata_fields().items():
            setattr(metadata, field_name, value)

        book = Book(
            book_id=book_id,
            run_id=run,
            metadata=metadata,
            sections=sections,
            chapters=chapters,
            excluded_segments=excluded,
            warnings=warnings,
            spine_order=[s.href for s in parsed.spine],
            text_preserved=book_preserved,
            text_normalized=book_norm.optional_normalized(),
            content_hash=content_hash(book_preserved) if book_preserved else "",
            extraction_quality={},
        )

        quality = _extraction_quality(
            parsed=parsed,
            documents=documents,
            sections=sections,
            chapters=chapters,
            excluded=excluded,
            validation=validation,
            warnings=warnings,
            book_preserved=book_preserved,
            repeated_headers=repeated_headers,
            min_chapter_confidence=cfg.min_chapter_confidence,
            book=book,
        )
        book.extraction_quality = quality
        for w in quality.get("warnings") or []:
            if isinstance(w, dict) and w.get("code") == "structure_gate_failed":
                if not any(existing.code == "structure_gate_failed" for existing in book.warnings):
                    book.warnings.append(
                        ExtractionWarning(
                            code=w["code"],
                            message=w.get("message") or "structure gate failed",
                            severity=w.get("severity") or "error",
                            details=w.get("details") or {},
                        )
                    )
                break

        logger.info(
            "Extracted %s: sections=%d chapters=%d paragraphs=%d sentences=%d excluded=%d",
            epub_path.name,
            len(sections),
            len(chapters),
            len(book.paragraphs),
            len(book.sentences),
            len(excluded),
        )
        return ExtractedBook(book=book, validation=validation, parsed=parsed, success=True)

    except Exception as exc:  # noqa: BLE001 — corpus runs must isolate failures
        logger.exception("Extraction failed for %s", epub_path)
        empty = _empty_book(epub_path, run, validation)
        return ExtractedBook(
            book=empty,
            validation=validation,
            success=False,
            error=f"{type(exc).__name__}: {exc}",
        )


def extract_book_or_raise(
    path: Path | str,
    *,
    run_id: str | None = None,
    config: ExtractorConfig | None = None,
) -> ExtractedBook:
    """Like :func:`extract_book` but raises :class:`EpubExtractionError` on failure."""
    result = extract_book(path, run_id=run_id, config=config)
    if not result.success:
        raise EpubExtractionError(
            result.error or "Extraction failed",
            validation=result.validation,
        )
    return result


def _empty_book(
    epub_path: Path, run_id: str, validation: ValidationResult
) -> Book:
    digest = ""
    try:
        if epub_path.is_file() and epub_path.stat().st_size > 0:
            digest = file_hash(epub_path)
    except OSError:
        digest = ""
    book_id = make_book_id(epub_path, source_hash=digest or None)
    return Book(
        book_id=book_id,
        run_id=run_id,
        metadata=BookMetadata(
            title=MetadataValue(original=epub_path.stem, normalized=epub_path.stem),
            source_filename=epub_path.name,
            source_path=str(epub_path),
            source_file_hash=digest,
            book_id=book_id,
        ),
        warnings=[
            ExtractionWarning(code=i.code, message=i.message, severity=i.severity)
            for i in validation.issues
        ],
        extraction_quality={"ok": False, "validation_ok": validation.ok},
    )


def _first_dc(meta: dict[str, Any], key: str) -> str | None:
    dc = meta.get("dc") or {}
    values = dc.get(key)
    if isinstance(values, list) and values:
        item = values[0]
        if isinstance(item, dict):
            return item.get("value") or None
        return str(item) if item else None
    return None


def _all_dc(meta: dict[str, Any], key: str) -> list[str]:
    dc = meta.get("dc") or {}
    values = dc.get(key) or []
    if not isinstance(values, list):
        return []
    out: list[str] = []
    for item in values:
        if isinstance(item, dict):
            v = item.get("value")
            if v:
                out.append(str(v))
        elif item:
            out.append(str(item))
    return out


def _ebooklib_dc_fallback(parsed: ParsedEpub, key: str) -> list[str]:
    """Pull Dublin Core values from ebooklib when the OPF parse missed them."""
    if parsed.book is None:
        return []
    try:
        values = parsed.book.get_metadata("DC", key) or []
    except Exception:  # noqa: BLE001
        return []
    out: list[str] = []
    for entry in values:
        # ebooklib returns (value, attrs) tuples.
        text = entry[0] if isinstance(entry, (tuple, list)) and entry else entry
        if isinstance(text, str) and text.strip():
            out.append(text.strip())
    return out


def _build_metadata(epub_path: Path, parsed: ParsedEpub, source_digest: str) -> BookMetadata:
    raw = parsed.metadata_raw
    title_orig = (
        _first_dc(raw, "title")
        or next(iter(_ebooklib_dc_fallback(parsed, "title")), None)
        or epub_path.stem
    )
    creators = _all_dc(raw, "creator") or _ebooklib_dc_fallback(parsed, "creator")
    authors = [
        MetadataValue(original=a, normalized=a.strip())
        for a in creators
        if a
    ]
    lang = _first_dc(raw, "language")
    identifiers: list[dict[str, str]] = []
    for item in (raw.get("dc") or {}).get("identifier") or []:
        if isinstance(item, dict):
            identifiers.append(
                {
                    "scheme": str(item.get("scheme") or ""),
                    "value": str(item.get("value") or ""),
                    "id": str(item.get("id") or ""),
                }
            )
        elif item:
            identifiers.append({"scheme": "", "value": str(item), "id": ""})

    book_id = make_book_id(epub_path, source_hash=source_digest, title=title_orig)
    return BookMetadata(
        title=MetadataValue(original=title_orig, normalized=title_orig.strip()),
        authors=authors,
        language=MetadataValue(original=lang, normalized=lang.lower() if lang else None),
        publisher=MetadataValue(
            original=_first_dc(raw, "publisher"),
            normalized=_first_dc(raw, "publisher"),
        ),
        publication_date=MetadataValue(
            original=_first_dc(raw, "date"),
            normalized=_first_dc(raw, "date"),
        ),
        identifiers=identifiers,
        description=MetadataValue(
            original=_first_dc(raw, "description"),
            normalized=_first_dc(raw, "description"),
        ),
        subjects=_all_dc(raw, "subject"),
        rights=MetadataValue(
            original=_first_dc(raw, "rights"),
            normalized=_first_dc(raw, "rights"),
        ),
        epub_version=parsed.epub_version,
        source_filename=epub_path.name,
        source_path=str(epub_path),
        source_file_hash=source_digest,
        book_id=book_id,
        extra={"opf_meta": raw.get("meta") or []},
    )


def _extract_spine_documents(
    parsed: ParsedEpub,
    cfg: ExtractorConfig,
) -> list[tuple[SpineItem, HtmlExtractionResult]]:
    documents: list[tuple[SpineItem, HtmlExtractionResult]] = []
    for item in parsed.spine:
        if not item.linear and not cfg.include_non_linear_spine:
            continue
        if not item.href:
            logger.warning("Spine item %s has no resolved href", item.idref)
            continue
        media = (item.media_type or "").lower()
        if media and "html" not in media and "xml" not in media:
            # Skip images/css/fonts that somehow appear in spine.
            if media.startswith("image/") or media in {
                "text/css",
                "application/font-woff",
                "application/vnd.ms-opentype",
            }:
                continue
        content = parsed.get_item_content(item.href)
        if content is None:
            # Try reading via ebooklib item id.
            if parsed.book is not None:
                try:
                    epub_item = parsed.book.get_item_with_id(item.idref)
                    if epub_item is not None:
                        content = epub_item.get_content()
                except Exception:  # noqa: BLE001
                    content = None
        if content is None:
            logger.warning("Missing content for spine href %s", item.href)
            documents.append(
                (
                    item,
                    HtmlExtractionResult(
                        href=item.href,
                        warnings=[f"Missing content for {item.href}"],
                    ),
                )
            )
            continue
        extraction = extract_xhtml_text(content, href=item.href)
        documents.append((item, extraction))
    return documents


def _collect_repeated_headers(
    documents: list[tuple[SpineItem, HtmlExtractionResult]],
) -> set[str]:
    line_lists: list[list[str]] = []
    for _, extraction in documents:
        lines: list[str] = []
        for block in extraction.blocks:
            lines.extend(block.text.splitlines())
        line_lists.append(lines)
    return bp.detect_repeated_headers(line_lists)


def _check_paragraph_offsets(
    section_id: str, text_preserved: str, paragraphs: list[Paragraph]
) -> str | None:
    """Cheap sanity check that paragraph ``char_start``/``char_end`` actually
    locate the paragraph's text inside the section's joined ``text_preserved``.

    Returns a short message describing the first mismatch found, or ``None``
    when every paragraph's offsets round-trip correctly.
    """
    for para in paragraphs:
        if para.char_start is None or para.char_end is None:
            return (
                f"section {section_id} paragraph {para.paragraph_id} is missing "
                "char_start/char_end"
            )
        if para.char_end - para.char_start != len(para.text_preserved):
            return (
                f"section {section_id} paragraph {para.paragraph_id} char_end-char_start "
                f"({para.char_end - para.char_start}) does not match text length "
                f"({len(para.text_preserved)})"
            )
        if text_preserved[para.char_start : para.char_end] != para.text_preserved:
            return (
                f"section {section_id} paragraph {para.paragraph_id} offsets do not "
                "locate its text within the section's joined text_preserved"
            )
    return None


def _blocks_to_paragraphs(
    *,
    draft: RawSectionDraft,
    book_id: str,
    section_id: str,
    chapter_id: str | None,
    epub_path: Path,
    cfg: ExtractorConfig,
    repeated_headers: set[str],
    position_ratio: float,
    excl_counter: int,
) -> tuple[list[Paragraph], list[ExcludedSegment], int]:
    paragraphs: list[Paragraph] = []
    excluded: list[ExcludedSegment] = []
    href = draft.source_hrefs[0] if draft.source_hrefs else None
    spine_index = draft.spine_indices[0] if draft.spine_indices else None

    base_prov = Provenance(
        source_epub=str(epub_path),
        source_href=href,
        spine_index=spine_index,
    )
    ctx = SegmentContext(
        book_id=book_id,
        section_id=section_id,
        chapter_id=chapter_id,
        provenance=base_prov,
        normalize_options=cfg.normalize_options,
    )

    def _paragraph_from_block(
        block: ExtractedBlock,
        *,
        para_index: int,
        included: bool,
        label: BoilerplateLabel,
        char_start: int,
    ) -> Paragraph:
        # ``char_start``/``char_end`` are absolute offsets into the section's
        # reconstructed ``text_preserved`` (paragraphs joined with "\n\n" —
        # see the join below and in ``extract_book``), not raw-HTML offsets;
        # HTML markup doesn't survive extraction, so this is the most
        # accurate absolute frame of reference available.
        para = segment_paragraph(
            block.text,
            index=para_index,
            ctx=ctx,
            is_dialogue=block.is_dialogue,
            is_heading=block.kind == "heading",
            is_poetry=block.kind == "poetry",
            heading_level=block.heading_level,
            included_in_analysis=included,
            char_start=char_start,
            char_end=char_start + len(block.text),
        )
        para.boilerplate_label = label
        for sent in para.sentences:
            sent.boilerplate_label = label
        para.images = [
            ImageMeta(
                alt_text=im.get("alt_text"),
                src=im.get("src"),
                position_hint=im.get("position_hint"),
            )
            for im in block.images
        ]
        return para

    para_index = 0
    char_cursor = 0
    for block in draft.blocks:
        block_char_start = char_cursor
        char_cursor += len(block.text) + len(_PARAGRAPH_JOIN_SEP)
        classification = (
            bp.classify_text(
                block.text,
                title=draft.title,
                structural_kind=draft.kind,
                is_heading=block.kind == "heading",
                position_ratio=position_ratio,
                repeated_header_texts=repeated_headers,
            )
            if cfg.classify_boilerplate
            else bp.ClassificationResult(
                label=BoilerplateLabel.NONE,
                confidence=1.0,
                reason="classification_disabled",
                include_in_analysis=True,
            )
        )

        include = classification.include_in_analysis and not bp.should_exclude_from_analysis(
            classification.label
        )
        # Chapter headings: keep in preservation, optionally thin for analysis.
        if classification.label == BoilerplateLabel.CHAPTER_HEADING:
            include = True

        # Front/back matter: never destroy source text. Product rule excludes it
        # from analysis when keep_*=True; when keep_*=False still preserve and
        # force excluded-segment marking.
        force_exclude_record = False
        if draft.kind == StructuralKind.FRONT_MATTER:
            include = False
            force_exclude_record = not cfg.keep_front_matter
        elif draft.kind == StructuralKind.BACK_MATTER:
            include = False
            force_exclude_record = not cfg.keep_back_matter

        if (not include and classification.label != BoilerplateLabel.NONE) or force_exclude_record:
            excl_id = make_excluded_id(book_id, excl_counter)
            excl_counter += 1
            excl_label = classification.label
            excl_reason = classification.reason
            if force_exclude_record and classification.label == BoilerplateLabel.NONE:
                excl_label = BoilerplateLabel.UNCERTAIN
                excl_reason = (
                    "keep_front_matter=false; preserved but marked excluded"
                    if draft.kind == StructuralKind.FRONT_MATTER
                    else "keep_back_matter=false; preserved but marked excluded"
                )
            excluded.append(
                ExcludedSegment(
                    excluded_id=excl_id,
                    book_id=book_id,
                    section_id=section_id,
                    chapter_id=chapter_id,
                    label=excl_label,
                    reason=excl_reason,
                    text_preserved=block.text,
                    content_hash=content_hash(block.text),
                    provenance=base_prov.model_copy(
                        update={
                            "anchor_id": block.anchor_id,
                            "content_hash": content_hash(block.text),
                        }
                    ),
                    cleaning_decisions=[
                        CleaningDecision(
                            action="exclude_from_analysis",
                            reason=excl_reason,
                            reversible=True,
                            details={
                                "label": getattr(excl_label, "value", excl_label),
                                "confidence": classification.confidence,
                                "keep_front_matter": cfg.keep_front_matter,
                                "keep_back_matter": cfg.keep_back_matter,
                                "structural_kind": getattr(draft.kind, "value", draft.kind),
                            },
                        )
                    ],
                )
            )
            # Still keep a preserved paragraph so text is not silently dropped.
            paragraphs.append(
                _paragraph_from_block(
                    block,
                    para_index=para_index,
                    included=False,
                    label=classification.label,
                    char_start=block_char_start,
                )
            )
            para_index += 1
            continue

        if not include:
            # Front/back matter with keep_*=True: preserve, exclude from analysis,
            # but do not always emit an ExcludedSegment for unlabeled body-like spans.
            paragraphs.append(
                _paragraph_from_block(
                    block,
                    para_index=para_index,
                    included=False,
                    label=classification.label,
                    char_start=block_char_start,
                )
            )
            para_index += 1
            continue

        paragraphs.append(
            _paragraph_from_block(
                block,
                para_index=para_index,
                included=True,
                label=classification.label,
                char_start=block_char_start,
            )
        )
        para_index += 1

    return paragraphs, excluded, excl_counter



def _chapter_structure_gate(
    *,
    sections: list[Section],
    chapters: list[Chapter],
    book: Book,
    nav_labels: list[str] | None = None,
) -> dict[str, Any]:
    """Evaluate chapter-linkage integrity for downstream confidence gating.

    Coverage (how much literary text is linked to chapters) is necessary but
    not sufficient. Topological checks compare reconstructed chapter titles
    against nav/TOC and in-body strong-heading evidence without treating any
    single source as ground truth.
    """
    from book_analyzer.epub.structure import (
        _CHAPTER_HEADING_RE,
        _label_looks_like_chapter,
        _looks_like_illustration_label,
        _looks_like_numbered_section,
    )

    analysis_sentences = [s for s in book.sentences if s.included_in_analysis]
    n_sent = len(analysis_sentences)
    n_with_chapter = sum(1 for s in analysis_sentences if s.chapter_id)
    null_frac = (1.0 - (n_with_chapter / n_sent)) if n_sent else 0.0

    sent_chars = sum(len(s.text_preserved or "") for s in analysis_sentences)
    linked_chars = sum(
        len(s.text_preserved or "") for s in analysis_sentences if s.chapter_id
    )
    coverage_ratio = (linked_chars / sent_chars) if sent_chars else 1.0

    chapter_chars = sum(len((c.text_preserved or "").strip()) for c in chapters)
    # "Empty" means title-only / near-empty stubs, not short but real chapters.
    # Fixture chapters and brief scenes often land in the 40–80 char range.
    from collections import Counter

    sents_per_chapter = Counter(
        s.chapter_id for s in analysis_sentences if s.chapter_id
    )
    empty_chapters = 0
    for c in chapters:
        body = (c.text_preserved or "").strip()
        title = (c.title or "").strip()
        title_only = (not body) or body == title or len(body) <= len(title) + 2
        no_sentences = sents_per_chapter.get(c.chapter_id, 0) == 0
        if title_only or (len(body) < 20 and no_sentences):
            empty_chapters += 1
    empty_rate = (empty_chapters / len(chapters)) if chapters else 0.0
    chapter_vs_sentence_ratio = (
        chapter_chars / sent_chars if sent_chars else (1.0 if not chapters else 0.0)
    )

    chapter_like_sections = sum(
        1
        for s in sections
        if s.kind
        in {
            StructuralKind.CHAPTER,
            StructuralKind.PROLOGUE,
            StructuralKind.EPILOGUE,
            StructuralKind.INTRODUCTION,
            StructuralKind.AFTERWORD,
            StructuralKind.INTERLUDE,
        }
        or (s.boundary_reason or "").startswith("spine_document_with_nav_title")
        or (s.boundary_reason or "") == "internal_heading_split"
    )

    # --- Topological evidence (nav/TOC + body strong headings) ---
    def _is_strong_label(label: str | None) -> bool:
        if not label:
            return False
        text = label.strip()
        if _looks_like_illustration_label(text):
            return False
        return bool(_CHAPTER_HEADING_RE.match(text) or _looks_like_numbered_section(text))

    nav_strong = [
        lab.strip()
        for lab in (nav_labels or [])
        if lab and _is_strong_label(lab) and _label_looks_like_chapter(lab)
    ]
    # Deduplicate while preserving order (TOC often repeats stave + subtitle).
    seen_nav: set[str] = set()
    expected_strong_headings: list[str] = []
    for lab in nav_strong:
        key = lab.casefold()
        if key in seen_nav:
            continue
        seen_nav.add(key)
        expected_strong_headings.append(lab)

    reconstructed_strong = [
        (c.title or "").strip()
        for c in chapters
        if c.title and _is_strong_label(c.title)
    ]
    expected_set = {t.casefold() for t in expected_strong_headings}
    reconstructed_set = {t.casefold() for t in reconstructed_strong}
    unmatched_nav = [t for t in expected_strong_headings if t.casefold() not in reconstructed_set]
    unmatched_reconstructed = [
        t for t in reconstructed_strong if expected_strong_headings and t.casefold() not in expected_set
    ]
    # Body heading evidence: section titles that look like strong chapter cues.
    body_strong = [
        (s.title or "").strip()
        for s in sections
        if s.title and _is_strong_label(s.title)
    ]
    heading_boundary_hits = sum(
        1
        for c in chapters
        if (c.boundary_reason or "")
        in {"internal_heading_split", "anchor_split", "multi_file_chapter_continuation"}
        and c.title
        and _is_strong_label(c.title)
    )
    # Monotonic numbering: extract trailing numerals / word-numbers when present.
    import re as _re

    _num_re = _re.compile(
        r"(?:chapter|stave|book|part|ch\.?)\s+"
        r"([0-9]+|i{1,3}|iv|v|vi{0,3}|ix|x{0,3}|one|two|three|four|five|six|"
        r"seven|eight|nine|ten|eleven|twelve)",
        _re.I,
    )
    _word_to_n = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
        "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
        "i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7,
        "viii": 8, "ix": 9, "x": 10, "xi": 11, "xii": 12,
    }

    def _heading_number(title: str) -> int | None:
        m = _num_re.search(title or "")
        if not m:
            return None
        token = m.group(1).lower()
        if token.isdigit():
            return int(token)
        return _word_to_n.get(token)

    nums = [n for n in (_heading_number(c.title or "") for c in chapters) if n is not None]
    numbering_monotonic = all(nums[i] < nums[i + 1] for i in range(len(nums) - 1)) if len(nums) >= 2 else True

    topology = {
        "expected_strong_heading_count": len(expected_strong_headings),
        "reconstructed_strong_heading_count": len(reconstructed_strong),
        "unmatched_strong_nav_headings": unmatched_nav[:20],
        "unmatched_strong_reconstructed_headings": unmatched_reconstructed[:20],
        "body_strong_heading_count": len(body_strong),
        "heading_to_boundary_correspondence": heading_boundary_hits,
        "numbering_monotonic": numbering_monotonic,
        "numbering_sequence": nums,
    }

    reasons: list[str] = []
    if n_sent > 0 and len(chapters) >= 1 and null_frac > 0.20:
        reasons.append("high_null_chapter_id_fraction")
    if len(chapters) >= 2 and coverage_ratio < 0.5:
        reasons.append("low_chapter_sentence_coverage")
    if len(chapters) >= 2 and chapter_vs_sentence_ratio < 0.5:
        reasons.append("low_chapter_text_vs_sentence_ratio")
    if len(chapters) >= 2 and empty_rate > 0.30:
        reasons.append("high_empty_chapter_rate")
    if n_sent > 0 and len(chapters) == 0 and chapter_like_sections >= 2:
        reasons.append("zero_chapters_despite_chapter_candidates")
    # Topological failures: require both weak coverage *and* a large shortfall
    # in reconstructed strong headings vs nav evidence. Title-string mismatches
    # alone (common when TOC labels differ from body headings) must not fail a
    # book that already has high sentence→chapter coverage — EPUB nav is
    # evidence, not ground truth.
    expected_n = len(expected_strong_headings)
    recon_n = len(reconstructed_strong)
    if (
        expected_n >= 5
        and coverage_ratio < 0.75
        and recon_n < max(2, int(0.5 * expected_n))
    ):
        reasons.append("nav_strong_heading_shortfall")
    if len(nums) >= 3 and not numbering_monotonic and coverage_ratio < 0.85:
        reasons.append("non_monotonic_chapter_numbering")

    if reasons:
        structure_status = "failed_structure"
    elif n_sent > 0 and len(chapters) == 0:
        # Poetry / essays / continuous prose: zero chapters is a valid
        # representation (neutral sections), not a hard failure.
        structure_status = "unavailable"
    elif (
        null_frac > 0.05
        or empty_rate > 0.10
        or coverage_ratio < 0.85
        or (
            expected_n >= 5
            and recon_n < max(2, int(0.75 * expected_n))
            and coverage_ratio < 0.95
        )
    ):
        structure_status = "degraded"
    else:
        structure_status = "ok"

    overall: str | None = None
    if structure_status == "failed_structure":
        overall = "low"
    elif structure_status in {"unavailable", "degraded"}:
        overall = "medium"

    return {
        "structure_status": structure_status,
        "structure_failure_reasons": reasons,
        "null_chapter_id_fraction": round(null_frac, 4),
        "chapter_sentence_coverage_ratio": round(coverage_ratio, 4),
        "chapter_vs_sentence_char_ratio": round(chapter_vs_sentence_ratio, 4),
        "empty_chapter_rate": round(empty_rate, 4),
        "empty_chapter_count": empty_chapters,
        "n_analysis_sentences": n_sent,
        "n_sentences_with_chapter_id": n_with_chapter,
        "n_chapter_like_sections": chapter_like_sections,
        "topology": topology,
        "suggested_overall_confidence": overall,
        "chapter_level_claims": (
            "ok"
            if structure_status == "ok"
            else ("degraded" if structure_status == "degraded" else "unavailable")
        ),
    }


def _extraction_quality(
    *,
    parsed: ParsedEpub,
    documents: list[tuple[SpineItem, HtmlExtractionResult]],
    sections: list[Section],
    chapters: list[Chapter],
    excluded: list[ExcludedSegment],
    validation: ValidationResult,
    warnings: list[ExtractionWarning],
    book_preserved: str,
    repeated_headers: set[str],
    min_chapter_confidence: float,
    book: Book | None = None,
) -> dict[str, Any]:
    """Build the real extraction-quality audit trail.

    Every field is derived directly from parsed structure, reconstructed
    sections, and content hashes already computed during extraction —
    nothing here is inferred or invented. Field names match what
    :func:`book_analyzer.reporting.extraction_quality.build_extraction_quality_payload`
    normalizes, so this dict can flow straight into the persisted report.
    """
    total_chars = sum(len(s.text_preserved) for s in sections)

    empty_or_suspicious_sections = [
        {"section_id": s.section_id, "title": s.title, "n_chars": len(s.text_preserved)}
        for s in sections
        if len(s.text_preserved.strip()) < 50
    ]

    n = len(book_preserved)
    samples = {
        "begin": book_preserved[:800] if n else "",
        "middle": book_preserved[max(0, n // 2 - 400) : n // 2 + 400] if n else "",
        "end": book_preserved[-800:] if n else "",
    }

    spine = [
        {
            "index": item.index,
            "idref": item.idref,
            "href": item.href,
            "media_type": item.media_type,
            "linear": item.linear,
        }
        for item in parsed.spine
    ]

    def _nav_summary(points: list[Any]) -> list[dict[str, Any]]:
        return [
            {"label": p.label, "href": p.href, "anchor": p.anchor, "level": p.level, "source": p.source}
            for p in points
        ]

    navigation = {
        "ncx_point_count": len(parsed.ncx_points),
        "nav_point_count": len(parsed.nav_points),
        "landmark_count": len(parsed.landmarks),
        "toc": _nav_summary(parsed.nav_points or parsed.ncx_points),
        "landmarks": _nav_summary(parsed.landmarks),
    }

    reconstructed_sections = [
        {
            "section_id": s.section_id,
            "index": s.index,
            "title": s.title,
            "kind": getattr(s.kind, "value", s.kind),
            "chapter_id": s.chapter_id,
            "confidence": s.confidence,
            "boundary_reason": s.boundary_reason,
            "included_in_analysis": s.included_in_analysis,
            "n_paragraphs": len(s.paragraphs),
            "n_chars": len(s.text_preserved),
            "source_hrefs": s.source_hrefs,
        }
        for s in sections
    ]

    chapter_boundaries = [
        {
            "id": s.section_id,
            "chapter_id": s.chapter_id,
            "accepted": s.chapter_id is not None,
            "confidence": s.confidence,
            "reason": s.boundary_reason,
            "kind": getattr(s.kind, "value", s.kind),
            "title": s.title,
        }
        for s in sections
    ]

    hash_to_paragraphs: dict[str, list[str]] = {}
    for s in sections:
        for p in s.paragraphs:
            if p.content_hash:
                hash_to_paragraphs.setdefault(p.content_hash, []).append(p.paragraph_id)
    duplicates = [
        {"content_hash": h, "count": len(ids), "paragraph_ids": ids}
        for h, ids in hash_to_paragraphs.items()
        if len(ids) > 1
    ]

    excluded_material = [
        {
            "excluded_id": e.excluded_id,
            "section_id": e.section_id,
            "label": getattr(e.label, "value", e.label),
            "reason": e.reason,
            "n_chars": len(e.text_preserved),
        }
        for e in excluded
    ]

    retained_front_back_matter = [
        {
            "section_id": s.section_id,
            "title": s.title,
            "kind": getattr(s.kind, "value", s.kind),
            "included_in_analysis": s.included_in_analysis,
            "n_chars": len(s.text_preserved or ""),
        }
        for s in sections
        if s.kind in {StructuralKind.FRONT_MATTER, StructuralKind.BACK_MATTER}
    ]

    href_to_anchors: dict[str, set[str]] = {}
    for item, extraction in documents:
        href_to_anchors[item.href] = {b.anchor_id for b in extraction.blocks if b.anchor_id}
    unresolved_anchors = [
        {"label": point.label, "href": point.href, "anchor": point.anchor, "source": point.source}
        for point in [*parsed.ncx_points, *parsed.nav_points, *parsed.landmarks]
        if point.anchor and point.anchor not in href_to_anchors.get(point.href.split("#", 1)[0], set())
    ]

    parse_warnings = list(parsed.warnings)

    encoding_warnings = [
        {"section_id": s.section_id, "replacement_chars": s.text_preserved.count("\ufffd")}
        for s in sections
        if "\ufffd" in s.text_preserved
    ]

    text_length_checks = {
        "total_preserved_chars": total_chars,
        "avg_chars_per_section": round(total_chars / len(sections), 1) if sections else 0,
        "sections_below_200_chars": sum(1 for s in sections if len(s.text_preserved.strip()) < 200),
    }

    possible_missing_content: list[dict[str, Any]] = []
    for _, extraction in documents:
        for w in extraction.warnings:
            possible_missing_content.append({"href": extraction.href, "warning": w})
        if not extraction.blocks and not extraction.warnings:
            possible_missing_content.append(
                {"href": extraction.href, "warning": "No content blocks extracted."}
            )

    possible_repeated_content = sorted(repeated_headers)

    confidence_floor = max(min_chapter_confidence - 0.2, 0.0)
    confidence_notes = [
        {
            "section_id": s.section_id,
            "confidence": s.confidence,
            "boundary_reason": s.boundary_reason,
            "note": "Confidence near the chapter-acceptance threshold; kept as a neutral section.",
        }
        for s in sections
        if s.chapter_id is None and confidence_floor <= s.confidence < min_chapter_confidence
    ]

    structure_gate: dict[str, Any] = {}
    if book is not None:
        nav_labels = [
            str(p.label)
            for p in (list(parsed.nav_points) + list(parsed.ncx_points))
            if getattr(p, "label", None)
        ]
        structure_gate = _chapter_structure_gate(
            sections=sections,
            chapters=chapters,
            book=book,
            nav_labels=nav_labels,
        )
        if structure_gate.get("structure_status") == "failed_structure":
            warnings.append(
                ExtractionWarning(
                    code="structure_gate_failed",
                    message=(
                        "Chapter structure gate failed: "
                        + ", ".join(structure_gate.get("structure_failure_reasons") or [])
                    ),
                    severity="error",
                    details=structure_gate,
                )
            )

    overall_confidence = structure_gate.get("suggested_overall_confidence")
    if overall_confidence is None:
        if not validation.ok or total_chars == 0:
            overall_confidence = "low"
        elif len(warnings) == 0 and structure_gate.get("structure_status", "ok") == "ok":
            overall_confidence = "high"
        elif len(warnings) < 5:
            overall_confidence = "medium"
        else:
            overall_confidence = "low"
    if structure_gate.get("structure_status") in {"failed_structure", "degraded", "unavailable"}:
        if overall_confidence == "high":
            overall_confidence = (
                "low"
                if structure_gate.get("structure_status") == "failed_structure"
                else "medium"
            )

    return {
        "ok": validation.ok and total_chars > 0,
        "validation_ok": validation.ok,
        "epub_version": parsed.epub_version,
        "n_source_documents": len(documents),
        "epub_files_discovered": [item.href for item, _ in documents],
        "spine": spine,
        "navigation": navigation,
        "reconstructed_sections": reconstructed_sections,
        "chapter_boundaries": chapter_boundaries,
        "samples": samples,
        "warnings": [w.model_dump(mode="json") for w in warnings],
        "empty_or_suspicious_sections": empty_or_suspicious_sections,
        "duplicates": duplicates,
        "excluded_material": excluded_material,
        "retained_front_back_matter": retained_front_back_matter,
        "unresolved_anchors": unresolved_anchors,
        "parse_warnings": parse_warnings,
        "encoding_warnings": encoding_warnings,
        "text_length_checks": text_length_checks,
        "possible_missing_content": possible_missing_content,
        "possible_repeated_content": possible_repeated_content,
        "confidence_notes": confidence_notes,
        "structure_gate": structure_gate,
        "structure_status": structure_gate.get("structure_status", "ok"),
        "overall_confidence": overall_confidence,
        # Legacy flat counters retained for callers/tests keyed on the older shape.
        "spine_count": len(parsed.spine),
        "document_count": len(documents),
        "section_count": len(sections),
        "chapter_count": len(chapters),
        "excluded_count": len(excluded),
        "total_preserved_chars": total_chars,
        "empty_sections": len(empty_or_suspicious_sections),
        "ncx_points": len(parsed.ncx_points),
        "nav_points": len(parsed.nav_points),
        "suspiciously_short": total_chars < 200 and len(parsed.spine) > 0,
    }
