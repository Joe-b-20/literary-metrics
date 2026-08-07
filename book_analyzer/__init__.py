"""Book Analyzer — local-first EPUB analysis instrument."""

from __future__ import annotations

from typing import Any

__version__ = "0.1.0"
__schema_version__ = "1.0.0"

_LAZY_EXPORTS = frozenset(
    {
        "ExtractedBook",
        "extract_book",
        "extract_book_or_raise",
        "make_run_id",
    }
)

__all__ = [
    "__version__",
    "__schema_version__",
    "ExtractedBook",
    "extract_book",
    "extract_book_or_raise",
    "make_run_id",
]


def __getattr__(name: str) -> Any:
    """Lazy exports so CLI/reporting import cleanly before optional modules load."""
    if name in {"ExtractedBook", "extract_book", "extract_book_or_raise"}:
        from book_analyzer.epub.extractor import (
            ExtractedBook,
            extract_book,
            extract_book_or_raise,
        )

        mapping = {
            "ExtractedBook": ExtractedBook,
            "extract_book": extract_book,
            "extract_book_or_raise": extract_book_or_raise,
        }
        return mapping[name]
    if name == "make_run_id":
        from book_analyzer.models.identifiers import make_run_id

        return make_run_id
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *_LAZY_EXPORTS, *__all__})
