"""Shared corpus-level topic space: fit once, compare in the same topic ids.

Exercises the real ``handle_corpus_topics`` -> ``handle_corpus_compare`` wiring
(book_analyzer/pipeline/handlers.py) end to end on tiny synthetic books so
per-book topic histograms are guaranteed to live in one shared topic space
rather than each book's own private topic ids.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from book_analyzer.config import AppConfig
from book_analyzer.persistence.io import read_parquet
from book_analyzer.persistence.paths import ensure_book_layout, ensure_layout
from book_analyzer.pipeline.handlers import handle_corpus_compare, handle_corpus_topics
from book_analyzer.pipeline.runner import BookJob

OCEAN_WORDS = [
    "ocean", "whale", "sea", "captain", "ship", "storm", "wave", "sailor", "harpoon", "tide",
]
FOREST_WORDS = [
    "forest", "tree", "leaf", "wolf", "deer", "hunter", "cabin", "river", "moss", "trail",
]


def _themed_sentences(words: list[str], n: int) -> list[str]:
    """Deterministic, thematically-consistent sentences from a fixed word bank."""
    out = []
    for i in range(n):
        w = [words[(i + k) % len(words)] for k in range(4)]
        out.append(
            f"The {w[0]} and the {w[1]} moved past the {w[2]} while the {w[3]} waited quietly."
        )
    return out


def _write_book_sentences(layout, book_id: str, sentences: list[str]) -> None:
    ensure_book_layout(layout, book_id)
    text_dir = layout.book_text_dir(book_id)
    rows = [
        {
            "sentence_id": f"{book_id}_s{i:04d}",
            "chapter_id": f"{book_id}_ch0",
            "section_id": f"{book_id}_sec0",
            "text": text,
            "included_in_analysis": True,
        }
        for i, text in enumerate(sentences)
    ]
    pd.DataFrame(rows).to_parquet(text_dir / "sentences.parquet")


@pytest.fixture
def three_book_corpus(tmp_path: Path):
    layout = ensure_layout(tmp_path / "outputs")

    # Overlapping vocabularies across books (mandate requires a *shared*
    # topic space, not per-book private ids): mostly-ocean, mostly-forest,
    # and a balanced mix so both themes recur across every book.
    book_sentences = {
        "book_ocean": _themed_sentences(OCEAN_WORDS, 8) + _themed_sentences(FOREST_WORDS, 2),
        "book_forest": _themed_sentences(FOREST_WORDS, 8) + _themed_sentences(OCEAN_WORDS, 2),
        "book_mixed": _themed_sentences(OCEAN_WORDS, 5) + _themed_sentences(FOREST_WORDS, 5),
    }
    for book_id, sentences in book_sentences.items():
        _write_book_sentences(layout, book_id, sentences)

    books = [
        BookJob(book_id=bid, source_path=Path(f"{bid}.epub"), source_hash=f"hash-{bid}")
        for bid in book_sentences
    ]

    config = AppConfig(output={"dir": tmp_path / "outputs"})
    config.models.topic_backend = "sklearn"  # deterministic + fast; no BERTopic dependency
    config.topics.min_documents = 6
    config.topics.short_book_threshold_sentences = 6
    config.topics.min_topic_size = 3
    config.topics.n_topics = 2

    return layout, config, books


def _run_corpus_topics(layout, config, books):
    return handle_corpus_topics(
        job=None, config=config, layout=layout, device=None, ctx={}, books=books
    )


def _run_corpus_compare(layout, config, books):
    return handle_corpus_compare(
        job=None, config=config, layout=layout, device=None, ctx={}, books=books
    )


def test_shared_topic_model_fits_and_is_available(three_book_corpus) -> None:
    layout, config, books = three_book_corpus
    result = _run_corpus_topics(layout, config, books)

    assert result.status in {"success", "partial"}, result.message

    meta_path = layout.corpus_dir / "corpus_topic_model_meta.json"
    assert meta_path.exists()
    meta_payload = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta_payload["available"] is True
    assert meta_payload["n_books_with_docs"] == 3
    assert meta_payload["n_docs"] == 30
    assert "sampling_strategy" in meta_payload
    assert "per_book_sampling" in meta_payload

    catalog_path = layout.corpus_dir / "corpus_topics.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    assert catalog["available"] is True
    assert len(catalog["topics"]) >= 1


def test_all_books_share_same_topic_histogram_dimensions(three_book_corpus) -> None:
    layout, config, books = three_book_corpus
    _run_corpus_topics(layout, config, books)

    hist_path = layout.corpus_dir / "topic_histograms.parquet"
    assert hist_path.exists()
    hist = read_parquet(hist_path)
    assert not hist.empty
    assert set(hist["book_id"]) == {b.book_id for b in books}

    topic_cols = [c for c in hist.columns if c.startswith("topic_")]
    assert topic_cols, "expected at least one shared topic column"

    # Every book — regardless of how many sentences it contributed — gets a
    # share vector over the *same* set of shared-topic columns (equal
    # dimensionality is the whole point of a shared corpus topic space).
    for book_id in hist["book_id"]:
        row = hist[hist["book_id"] == book_id].iloc[0]
        assert len(row[topic_cols]) == len(topic_cols)
        shares = row[topic_cols].astype(float)
        # Shares are a proper (non-negative) distribution over shared topics.
        assert (shares >= -1e-9).all()


def test_topic_ids_are_shared_across_books_not_private(three_book_corpus) -> None:
    layout, config, books = three_book_corpus
    _run_corpus_topics(layout, config, books)

    catalog = json.loads((layout.corpus_dir / "corpus_topics.json").read_text(encoding="utf-8"))
    catalog_topic_ids = sorted(t["topic_id"] for t in catalog["topics"])
    assert catalog_topic_ids, "expected a non-empty shared topic catalog"

    hist = read_parquet(layout.corpus_dir / "topic_histograms.parquet")
    hist_topic_ids = sorted(
        int(c.split("_", 1)[1]) for c in hist.columns if c.startswith("topic_")
    )
    # The histogram's topic columns are exactly the catalog's topic ids: one
    # shared vocabulary of topics, not a re-numbered id space per book.
    assert hist_topic_ids == catalog_topic_ids

    # At least two distinct books must have contributed docs assigned to a
    # real (non-outlier) topic for the shared space to be meaningful.
    topic_cols = [f"topic_{t}" for t in catalog_topic_ids]
    books_with_mass = hist[(hist[topic_cols].astype(float).sum(axis=1)) > 1e-9]
    assert len(books_with_mass) >= 2


def test_compare_receives_topic_shares_and_scores_non_nan(three_book_corpus) -> None:
    layout, config, books = three_book_corpus
    topics_result = _run_corpus_topics(layout, config, books)
    assert topics_result.status in {"success", "partial"}

    compare_result = _run_corpus_compare(layout, config, books)
    assert compare_result.status == "success"

    sim_path = layout.corpus_dir / "similarity_matrices" / "topic.parquet"
    assert sim_path.exists()
    topic_sim = read_parquet(sim_path)
    assert not topic_sim.empty

    arr = topic_sim.to_numpy(dtype=float)
    n = len(topic_sim.index)
    off_diag_mask = ~np.eye(n, dtype=bool)
    off_diag = arr[off_diag_mask]
    assert np.isfinite(off_diag).any(), "expected at least one non-NaN topic similarity pair"

    comparisons = read_parquet(layout.corpus_dir / "book_comparisons.parquet")
    topic_rows = comparisons[comparisons["resemblance_type"] == "topic"]
    assert not topic_rows.empty
    assert topic_rows["score"].notna().any()


def test_too_few_books_reports_unavailable_honestly(tmp_path: Path) -> None:
    layout = ensure_layout(tmp_path / "outputs")
    _write_book_sentences(layout, "lonely_book", _themed_sentences(OCEAN_WORDS, 8))
    books = [BookJob(book_id="lonely_book", source_path=Path("x.epub"), source_hash="h")]
    config = AppConfig(output={"dir": tmp_path / "outputs"})
    config.models.topic_backend = "sklearn"

    result = handle_corpus_topics(job=None, config=config, layout=layout, device=None, ctx={}, books=books)
    assert result.status == "unavailable"

    meta = json.loads((layout.corpus_dir / "corpus_topic_model_meta.json").read_text(encoding="utf-8"))
    assert meta["available"] is False
    assert meta["limitations"]
