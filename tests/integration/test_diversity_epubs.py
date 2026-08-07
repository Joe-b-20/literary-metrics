"""Integration tests against the downloaded diversity EPUB corpus.

These books cover Gutenberg EPUB2, Internet Archive EPUB3 (page-scan layouts),
French-language packages, poetry, plays, and very large multi-work collections.
They live under ``epub_books_diversity/`` and are skipped when absent
(optional offline corpus; not required for unit-test CI).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from book_analyzer.epub.extractor import extract_book
from book_analyzer.epub.validator import validate_epub

ROOT = Path(__file__).resolve().parents[2]
DIVERSITY_DIR = ROOT / "epub_books_diversity"
DRM_DIR = DIVERSITY_DIR / "known_drm"

# Large multi-work collections are slow; keep the all-corpus loop usable.
_SLOW_OR_HUGE = {
    "Complete_Works_Shakespeare.epub",
}


def _diversity_epubs() -> list[Path]:
    if not DIVERSITY_DIR.is_dir():
        return []
    return sorted(p for p in DIVERSITY_DIR.glob("*.epub") if p.is_file())


@pytest.fixture(scope="module")
def diversity_epubs() -> list[Path]:
    epubs = _diversity_epubs()
    if not epubs:
        pytest.skip(
            "No EPUBs in epub_books_diversity/ — optional diversity corpus not downloaded"
        )
    return epubs


def test_diversity_corpus_extracts(diversity_epubs: list[Path]) -> None:
    """Every non-DRM diversity EPUB must validate and extract usable text."""
    failures: list[str] = []
    for path in diversity_epubs:
        if path.name in _SLOW_OR_HUGE:
            # Covered by the named parametrize below; skip here to keep the
            # full-corpus loop reasonably fast.
            continue
        result = extract_book(path)
        if not result.success:
            failures.append(f"{path.name}: extract failed: {result.error}")
            continue
        book = result.book
        if not book.sections:
            failures.append(f"{path.name}: no sections")
        if not (book.text_preserved or "").strip():
            failures.append(f"{path.name}: empty preserved text")
        elif len(book.text_preserved) < 500:
            failures.append(
                f"{path.name}: suspiciously short text ({len(book.text_preserved)} chars)"
            )
        if book.paragraphs is not None and len(book.paragraphs) == 0:
            failures.append(f"{path.name}: no paragraphs")
    assert not failures, "Diversity corpus extraction failures:\n" + "\n".join(failures)


@pytest.mark.parametrize(
    "name",
    [
        "Alice_in_Wonderland.epub",
        "War_and_Peace.epub",
        "Les_Miserables_FR.epub",
        "IA_Walden.epub",
        "Leaves_of_Grass.epub",
        "Hamlet.epub",
        "Complete_Works_Shakespeare.epub",
    ],
)
def test_named_diversity_book(name: str) -> None:
    path = DIVERSITY_DIR / name
    if not path.exists():
        pytest.skip(f"{name} not downloaded (optional diversity corpus)")
    result = extract_book(path)
    assert result.success, result.error
    assert result.book.sections
    assert result.book.paragraphs
    assert len(result.book.text_preserved) > 1000
    assert result.parsed is not None
    assert result.parsed.spine


def test_epub3_ia_layout_extracts() -> None:
    """Internet Archive EPUB3 packages use EPUB/content.opf + page_N.html spines."""
    path = DIVERSITY_DIR / "IA_Walden.epub"
    if not path.exists():
        pytest.skip("IA_Walden.epub not downloaded (optional diversity corpus)")
    result = extract_book(path)
    assert result.success, result.error
    assert result.parsed is not None
    assert result.parsed.epub_version == "3.0"
    assert result.parsed.package_path and result.parsed.package_path.startswith("EPUB/")
    # Page-scan books may have no chapter headings — neutral sections are fine.
    assert len(result.book.sections) > 10
    assert len(result.book.text_preserved) > 10_000
    assert result.book.paragraphs


def test_known_drm_rejected() -> None:
    """LCP / AES-encrypted packages must fail validation, not silently extract."""
    if not DRM_DIR.is_dir():
        pytest.skip("No known_drm/ fixtures (optional diversity corpus)")
    drm_epubs = sorted(DRM_DIR.glob("*.epub"))
    if not drm_epubs:
        pytest.skip("No known_drm/*.epub fixtures (optional diversity corpus)")
    for path in drm_epubs:
        validation = validate_epub(path)
        assert not validation.ok, f"{path.name} should fail validation"
        assert validation.possibly_drm or any(
            i.code == "possible_drm" for i in validation.errors
        ), f"{path.name} should be flagged as DRM"
        result = extract_book(path)
        assert not result.success, f"{path.name} must not extract successfully under DRM"
