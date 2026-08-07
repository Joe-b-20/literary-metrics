"""Lightweight integration smoke tests using a real EPUB when present."""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EPUB_DIR = ROOT / "epub_books"


@pytest.fixture(scope="module")
def sample_epub() -> Path:
    if not EPUB_DIR.is_dir():
        pytest.skip("epub_books/ directory missing — optional local corpus not present")
    candidates = sorted(EPUB_DIR.glob("*.epub"))
    if not candidates:
        pytest.skip("No EPUB files in epub_books/ — optional local corpus not present")
    # Prefer a shorter title when available
    for name in ("The_Metamorphosis.epub", "Animal_Farm.epub", "Candide-2.epub"):
        path = EPUB_DIR / name
        if path.exists():
            return path
    return candidates[0]


def test_extract_and_mechanical_sentiment(sample_epub: Path) -> None:
    from book_analyzer.analysis.dialogue import analyze_dialogue
    from book_analyzer.analysis.mechanical import analyze_mechanical
    from book_analyzer.analysis.sentiment import analyze_sentiment
    from book_analyzer.epub.extractor import extract_book

    result = extract_book(sample_epub)
    assert result.success, result.error
    book = result.book
    assert book.sections
    assert book.paragraphs
    assert book.sentences
    assert book.text_preserved
    assert len(book.text_preserved) > 500

    sentences = []
    analysis_sents = [s for s in book.sentences if s.included_in_analysis]
    assert analysis_sents
    for i, sent in enumerate(analysis_sents):
        sentences.append(
            {
                "sentence_id": sent.sentence_id,
                "paragraph_id": sent.paragraph_id,
                "chapter_id": sent.chapter_id,
                "text": sent.text_normalized or sent.text_preserved,
                "position": i / max(len(analysis_sents) - 1, 1),
            }
        )
        if len(sentences) >= 300:
            break

    assert sentences
    mechanical = analyze_mechanical(sentences, book_id=book.book_id)
    sentiment = analyze_sentiment(sentences, book_id=book.book_id)
    dialogue = analyze_dialogue(sentences, book_id=book.book_id)
    assert not mechanical["sentence"].empty
    assert "n_words" in mechanical["sentence"].columns
    assert "compound" in sentiment["sentence"].columns
    assert len(sentiment["sentence"]) == len(sentences)
    dlg_cols = dialogue["sentence"].columns
    assert "has_dialogue" in dlg_cols
    assert "dialogue_word_ratio" in dlg_cols


def test_cli_discover() -> None:
    from book_analyzer.cli import discover_epubs, discover_input_dir

    if not EPUB_DIR.is_dir():
        pytest.skip("epub_books/ directory missing — optional local corpus not present")
    found = discover_input_dir(cwd=ROOT)
    assert found is not None
    assert found.resolve() == EPUB_DIR.resolve()
    epubs = discover_epubs(EPUB_DIR)
    assert epubs
    assert all(p.suffix.lower() == ".epub" for p in epubs)
