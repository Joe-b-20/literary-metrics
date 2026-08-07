"""Text processing utilities: normalization, segmentation, and language detection."""

from book_analyzer.text.language import (
    DEFAULT_MIN_CONFIDENCE,
    ENGLISH_LANG_CODES,
    UNRELIABLE_STATUSES,
    LanguageDetectionResult,
    detect_language,
    english_gate,
    is_english,
)
from book_analyzer.text.normalize import NormalizedText, NormalizeOptions, normalize_text
from book_analyzer.text.segment import (
    SegmentContext,
    segment_paragraph,
    segment_text_into_paragraphs,
    split_paragraph_blocks,
    split_sentences,
)

__all__ = [
    "DEFAULT_MIN_CONFIDENCE",
    "ENGLISH_LANG_CODES",
    "UNRELIABLE_STATUSES",
    "LanguageDetectionResult",
    "NormalizeOptions",
    "NormalizedText",
    "SegmentContext",
    "detect_language",
    "english_gate",
    "is_english",
    "normalize_text",
    "segment_paragraph",
    "segment_text_into_paragraphs",
    "split_paragraph_blocks",
    "split_sentences",
]
