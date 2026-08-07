"""Public EPUB package API."""

from book_analyzer.epub.discovery import default_epub_root, discover_epubs
from book_analyzer.epub.extractor import ExtractedBook, ExtractorConfig, extract_book
from book_analyzer.epub.validator import ValidationResult, validate_epub

__all__ = [
    "ExtractedBook",
    "ExtractorConfig",
    "ValidationResult",
    "default_epub_root",
    "discover_epubs",
    "extract_book",
    "validate_epub",
]
