"""Book-level metadata models extracted from EPUB package documents."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

LanguageDetectionStatus = Literal["ok", "low_confidence", "empty", "unknown", "unavailable"]


class MetadataValue(BaseModel):
    """Pair of original and optionally normalized metadata values.

    EPUB metadata is often inaccurate; both forms are retained for audit.
    """

    model_config = ConfigDict(validate_assignment=True)

    original: str | None = None
    normalized: str | None = None


class LanguageCandidate(BaseModel):
    """One ranked language hypothesis from automatic detection."""

    model_config = ConfigDict(validate_assignment=True)

    language: str = Field(min_length=1, description="ISO 639-1 / langdetect language code.")
    probability: float = Field(ge=0.0, le=1.0, description="Detector probability in [0, 1].")


class BookMetadata(BaseModel):
    """Bibliographic and technical metadata for an extracted EPUB."""

    model_config = ConfigDict(validate_assignment=True)

    title: MetadataValue = Field(default_factory=MetadataValue)
    authors: list[MetadataValue] = Field(default_factory=list)
    language: MetadataValue = Field(
        default_factory=MetadataValue,
        description="Language as declared in EPUB dc:language metadata (may be missing or wrong).",
    )
    detected_language: str | None = Field(
        default=None,
        description="Best-guess ISO 639-1 code from automatic language detection.",
    )
    detected_language_confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Confidence (0-1) of detected_language from langdetect.detect_langs.",
    )
    language_detection_status: LanguageDetectionStatus | None = Field(
        default=None,
        description="One of 'ok', 'low_confidence', 'empty', 'unknown', 'unavailable'.",
    )
    language_detection_reason: str | None = Field(
        default=None,
        description="Human-readable explanation when language_detection_status is not 'ok'.",
    )
    language_candidates: list[LanguageCandidate] = Field(
        default_factory=list,
        description="Ranked (language, probability) candidates from detection.",
    )
    publisher: MetadataValue = Field(default_factory=MetadataValue)
    publication_date: MetadataValue = Field(default_factory=MetadataValue)
    identifiers: list[dict[str, str]] = Field(
        default_factory=list,
        description="Raw identifier records, e.g. {'scheme': 'ISBN', 'value': '...'}.",
    )
    description: MetadataValue = Field(default_factory=MetadataValue)
    subjects: list[str] = Field(default_factory=list)
    rights: MetadataValue = Field(default_factory=MetadataValue)
    epub_version: str | None = None
    source_filename: str = ""
    source_path: str = ""
    source_file_hash: str = ""
    book_id: str = ""
    extra: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional package metadata not mapped to first-class fields.",
    )

    def display_title(self) -> str:
        """Best available title for human-facing reports."""
        for candidate in (self.title.normalized, self.title.original):
            if candidate and candidate.strip():
                return candidate.strip()
        if self.source_filename and self.source_filename.strip():
            return self.source_filename.strip()
        return "Untitled"

    def display_authors(self) -> list[str]:
        """Best available author names (whitespace-stripped, empties omitted)."""
        names: list[str] = []
        for author in self.authors:
            name = (author.normalized or author.original or "").strip()
            if name:
                names.append(name)
        return names
