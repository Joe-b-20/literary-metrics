"""Canonical Pydantic text-unit models for the Book Analyzer.

Every unit carries provenance so analytical outputs can be joined without
depending on row order. Two text layers are supported:

* **preserved** – faithful extraction with minimal intervention
* **normalized** – analysis-ready text; omitted (``None``) only when identical
  to the preserved text
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from book_analyzer.models.metadata import BookMetadata

WarningSeverity = Literal["error", "warning", "info"]


def _analysis_text(preserved: str, normalized: str | None) -> str:
    """Prefer normalized text when it differs; otherwise use preserved."""
    return normalized if normalized is not None else preserved


def _validate_char_span(char_start: int | None, char_end: int | None) -> None:
    if char_start is not None and char_start < 0:
        raise ValueError(f"char_start must be >= 0, got {char_start}")
    if char_end is not None and char_end < 0:
        raise ValueError(f"char_end must be >= 0, got {char_end}")
    if char_start is not None and char_end is not None and char_end < char_start:
        raise ValueError(f"char_end ({char_end}) must be >= char_start ({char_start})")


class StructuralKind(str, Enum):
    """High-level structural classification of a section or chapter."""

    CHAPTER = "chapter"
    SECTION = "section"
    PART = "part"
    PROLOGUE = "prologue"
    EPILOGUE = "epilogue"
    INTRODUCTION = "introduction"
    AFTERWORD = "afterword"
    INTERLUDE = "interlude"
    APPENDIX = "appendix"
    FRONT_MATTER = "front_matter"
    BACK_MATTER = "back_matter"
    UNKNOWN = "unknown"
    NEUTRAL = "neutral"


class BoilerplateLabel(str, Enum):
    """Labels applied by the boilerplate classifier without destroying content."""

    TITLE_PAGE = "title_page"
    COPYRIGHT = "copyright"
    TABLE_OF_CONTENTS = "table_of_contents"
    DEDICATION = "dedication"
    ACKNOWLEDGMENTS = "acknowledgments"
    CHAPTER_HEADING = "chapter_heading"
    RUNNING_HEADER = "running_header"
    RUNNING_FOOTER = "running_footer"
    THE_END = "the_end"
    PUBLISHER_AD = "publisher_ad"
    INDEX = "index"
    ENDNOTES = "endnotes"
    SCENE_BREAK = "scene_break"
    EPIGRAPH = "epigraph"
    NONE = "none"
    UNCERTAIN = "uncertain"


class CleaningDecision(BaseModel):
    """Auditable record of a cleaning or classification decision."""

    model_config = ConfigDict(validate_assignment=True)

    action: str = Field(min_length=1, description="Machine-readable action name, e.g. 'normalize_whitespace'.")
    reason: str = Field(min_length=1, description="Human-readable justification.")
    reversible: bool = True
    details: dict[str, Any] = Field(default_factory=dict)


class Provenance(BaseModel):
    """Source location and extraction provenance for a text unit."""

    model_config = ConfigDict(validate_assignment=True)

    source_epub: str = Field(min_length=1, description="Absolute or relative path to the source EPUB.")
    source_href: str | None = Field(
        default=None,
        description="Manifest href of the XHTML document within the EPUB.",
    )
    spine_index: int | None = Field(
        default=None,
        ge=0,
        description="Zero-based position in the OPF spine reading order.",
    )
    anchor_id: str | None = Field(
        default=None,
        description="HTML id/anchor within the source document, if known.",
    )
    char_start: int | None = Field(
        default=None,
        description="Start offset within the preserved section text, if known.",
    )
    char_end: int | None = Field(
        default=None,
        description="End offset (exclusive) within the preserved section text.",
    )
    content_hash: str | None = Field(
        default=None,
        description="SHA-256 of the preserved text for integrity checks.",
    )

    @model_validator(mode="after")
    def _check_char_span(self) -> Provenance:
        _validate_char_span(self.char_start, self.char_end)
        return self


class ImageMeta(BaseModel):
    """Metadata retained for an image encountered during HTML extraction."""

    model_config = ConfigDict(validate_assignment=True)

    alt_text: str | None = None
    src: str | None = None
    position_hint: str | None = Field(
        default=None,
        description="Approximate location descriptor, e.g. 'before_paragraph_3'.",
    )


class Sentence(BaseModel):
    """A single sentence with dual text layers and provenance."""

    model_config = ConfigDict(validate_assignment=True)

    sentence_id: str = Field(min_length=1)
    paragraph_id: str = Field(min_length=1)
    book_id: str = Field(min_length=1)
    section_id: str = Field(min_length=1)
    chapter_id: str | None = None
    index: int = Field(ge=0, description="Zero-based index within the parent paragraph.")
    text_preserved: str
    text_normalized: str | None = Field(
        default=None,
        description="Normalized text when it differs from preserved; else None.",
    )
    char_start: int | None = None
    char_end: int | None = None
    content_hash: str = Field(min_length=1)
    included_in_analysis: bool = True
    cleaning_decisions: list[CleaningDecision] = Field(default_factory=list)
    provenance: Provenance
    boilerplate_label: BoilerplateLabel = BoilerplateLabel.NONE

    @model_validator(mode="after")
    def _check_char_span(self) -> Sentence:
        _validate_char_span(self.char_start, self.char_end)
        return self

    def analysis_text(self) -> str:
        """Text for analysis: normalized when present, otherwise preserved."""
        return _analysis_text(self.text_preserved, self.text_normalized)


class Paragraph(BaseModel):
    """A paragraph composed of ordered sentences."""

    model_config = ConfigDict(validate_assignment=True)

    paragraph_id: str = Field(min_length=1)
    book_id: str = Field(min_length=1)
    section_id: str = Field(min_length=1)
    chapter_id: str | None = None
    index: int = Field(ge=0, description="Zero-based index within the parent section.")
    text_preserved: str
    text_normalized: str | None = Field(
        default=None,
        description="Normalized text when it differs from preserved; else None.",
    )
    char_start: int | None = None
    char_end: int | None = None
    content_hash: str = Field(min_length=1)
    included_in_analysis: bool = True
    is_dialogue: bool = False
    is_heading: bool = False
    is_poetry: bool = False
    heading_level: int | None = Field(
        default=None,
        ge=1,
        le=6,
        description="HTML heading level 1–6 when is_heading is true.",
    )
    cleaning_decisions: list[CleaningDecision] = Field(default_factory=list)
    provenance: Provenance
    boilerplate_label: BoilerplateLabel = BoilerplateLabel.NONE
    sentences: list[Sentence] = Field(default_factory=list)
    images: list[ImageMeta] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_char_span(self) -> Paragraph:
        _validate_char_span(self.char_start, self.char_end)
        return self

    def analysis_text(self) -> str:
        """Text for analysis: normalized when present, otherwise preserved."""
        return _analysis_text(self.text_preserved, self.text_normalized)


class Chapter(BaseModel):
    """A confidently identified chapter spanning one or more sections."""

    model_config = ConfigDict(validate_assignment=True)

    chapter_id: str = Field(min_length=1)
    book_id: str = Field(min_length=1)
    index: int = Field(ge=0)
    title: str | None = None
    kind: StructuralKind = StructuralKind.CHAPTER
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    boundary_reason: str = Field(
        default="",
        description="How the chapter boundary was determined.",
    )
    section_ids: list[str] = Field(default_factory=list)
    text_preserved: str = ""
    text_normalized: str | None = Field(
        default=None,
        description="Normalized text when it differs from preserved; else None.",
    )
    content_hash: str = ""
    included_in_analysis: bool = True
    provenance: Provenance | None = None

    def analysis_text(self) -> str:
        """Text for analysis: normalized when present, otherwise preserved."""
        return _analysis_text(self.text_preserved, self.text_normalized)


class Section(BaseModel):
    """Neutral structural unit derived from spine documents and heading cues.

    When chapter identity is uncertain, content lives here without inventing
    a chapter title or boundary.
    """

    model_config = ConfigDict(validate_assignment=True)

    section_id: str = Field(min_length=1)
    book_id: str = Field(min_length=1)
    index: int = Field(ge=0)
    title: str | None = None
    kind: StructuralKind = StructuralKind.NEUTRAL
    chapter_id: str | None = None
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    boundary_reason: str = ""
    text_preserved: str = ""
    text_normalized: str | None = Field(
        default=None,
        description="Normalized text when it differs from preserved; else None.",
    )
    content_hash: str = ""
    included_in_analysis: bool = True
    source_hrefs: list[str] = Field(default_factory=list)
    spine_indices: list[int] = Field(default_factory=list)
    cleaning_decisions: list[CleaningDecision] = Field(default_factory=list)
    provenance: Provenance | None = None
    paragraphs: list[Paragraph] = Field(default_factory=list)
    boilerplate_label: BoilerplateLabel = BoilerplateLabel.NONE

    @field_validator("spine_indices")
    @classmethod
    def _nonnegative_spine_indices(cls, value: list[int]) -> list[int]:
        for idx in value:
            if idx < 0:
                raise ValueError(f"spine_indices entries must be >= 0, got {idx}")
        return value

    def analysis_text(self) -> str:
        """Text for analysis: normalized when present, otherwise preserved."""
        return _analysis_text(self.text_preserved, self.text_normalized)


class ExcludedSegment(BaseModel):
    """Material retained in the preservation layer but excluded from analysis.

    Exclusion never destroys content; it records classification and rationale.
    ``included_in_analysis`` is always ``False``.
    """

    model_config = ConfigDict(validate_assignment=True)

    excluded_id: str = Field(min_length=1)
    book_id: str = Field(min_length=1)
    section_id: str | None = None
    chapter_id: str | None = None
    label: BoilerplateLabel
    reason: str = Field(min_length=1)
    text_preserved: str
    content_hash: str = Field(min_length=1)
    included_in_analysis: bool = False
    provenance: Provenance
    cleaning_decisions: list[CleaningDecision] = Field(default_factory=list)

    @field_validator("included_in_analysis", mode="before")
    @classmethod
    def _always_excluded(cls, _value: Any) -> bool:
        return False


class ExtractionWarning(BaseModel):
    """Structured warning produced during extraction or validation."""

    model_config = ConfigDict(validate_assignment=True)

    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    severity: WarningSeverity = "warning"
    source_href: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class Book(BaseModel):
    """Complete extracted book with preservation and analysis layers."""

    model_config = ConfigDict(validate_assignment=True)

    book_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    metadata: BookMetadata
    sections: list[Section] = Field(default_factory=list)
    chapters: list[Chapter] = Field(default_factory=list)
    excluded_segments: list[ExcludedSegment] = Field(default_factory=list)
    warnings: list[ExtractionWarning] = Field(default_factory=list)
    spine_order: list[str] = Field(
        default_factory=list,
        description="Manifest hrefs in OPF spine reading order.",
    )
    text_preserved: str = Field(
        default="",
        description="Full-book preserved text joined from sections.",
    )
    text_normalized: str | None = Field(
        default=None,
        description="Normalized text when it differs from preserved; else None.",
    )
    content_hash: str = ""
    extraction_quality: dict[str, Any] = Field(default_factory=dict)

    def analysis_text(self) -> str:
        """Text for analysis: normalized when present, otherwise preserved."""
        return _analysis_text(self.text_preserved, self.text_normalized)

    @property
    def paragraphs(self) -> list[Paragraph]:
        """Flatten paragraphs across all sections in reading order."""
        result: list[Paragraph] = []
        for section in self.sections:
            result.extend(section.paragraphs)
        return result

    @property
    def sentences(self) -> list[Sentence]:
        """Flatten sentences across all paragraphs in reading order."""
        result: list[Sentence] = []
        for paragraph in self.paragraphs:
            result.extend(paragraph.sentences)
        return result
