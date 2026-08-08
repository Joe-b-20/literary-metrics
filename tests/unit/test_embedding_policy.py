"""Embedding / comparison language policy."""

from __future__ import annotations

from book_analyzer.analysis.embedding_policy import (
    MULTILINGUAL_EMBEDDING_MODEL,
    corpus_requires_multilingual,
    model_is_multilingual,
    resolve_embedding_model,
    semantic_models_compatible,
)
from book_analyzer.corpus.validity import status_from_coverage
from book_analyzer.pipeline.handlers import _lexical_vector_for_book


def test_resolve_prefers_multilingual_when_flag_set() -> None:
    model = resolve_embedding_model(
        "sentence-transformers/all-MiniLM-L6-v2",
        prefer_multilingual=True,
        book_language="en",
    )
    assert model == MULTILINGUAL_EMBEDDING_MODEL
    assert model_is_multilingual(model)


def test_resolve_forces_multilingual_for_french_even_without_flag() -> None:
    model = resolve_embedding_model(
        "sentence-transformers/all-MiniLM-L6-v2",
        prefer_multilingual=False,
        book_language="fr",
        book_language_status="ok",
    )
    assert model == MULTILINGUAL_EMBEDDING_MODEL


def test_corpus_with_french_requires_multilingual() -> None:
    assert corpus_requires_multilingual(["en", "fr"]) is True
    assert corpus_requires_multilingual(["en", "en-US"]) is False


def test_semantic_models_must_match() -> None:
    assert semantic_models_compatible(
        MULTILINGUAL_EMBEDDING_MODEL, MULTILINGUAL_EMBEDDING_MODEL
    )
    assert not semantic_models_compatible(
        "sentence-transformers/all-MiniLM-L6-v2",
        MULTILINGUAL_EMBEDDING_MODEL,
    )


def test_coverage_status_thresholds() -> None:
    assert status_from_coverage(available=["a", "b"], expected=["a", "b"]) == "fully_supported"
    assert (
        status_from_coverage(available=["a"], expected=["a", "b", "c"], min_partial=0.3)
        == "partially_supported"
    )
    assert status_from_coverage(available=[], expected=["a"]) == "unavailable"


def test_lexical_vector_none_for_french(tmp_path) -> None:
    import pandas as pd

    analysis = tmp_path / "analysis"
    analysis.mkdir()
    pd.DataFrame(
        {"function_word": ["the", "a"], "proportion": [0.01, 0.02]}
    ).to_parquet(analysis / "lexical_function_words.parquet", index=False)
    pd.DataFrame([{"pos_NOUN_prop": 0.3}]).to_parquet(analysis / "pos_book.parquet", index=False)
    assert (
        _lexical_vector_for_book(
            analysis, language="fr", language_status="ok", language_confidence=0.99
        )
        is None
    )
    # English with both FW + POS is allowed.
    eng = _lexical_vector_for_book(
        analysis, language="en", language_status="ok", language_confidence=0.99
    )
    assert eng is not None
    assert "fw_the" in eng
