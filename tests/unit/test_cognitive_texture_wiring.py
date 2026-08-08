"""Regression tests for cognitive-texture component wiring.

``compute_cognitive_texture`` silently dropped ``lexical_diversity`` and
``topic_mixture`` when the pipeline handler failed to attach the right
sub-keys (``lexical.diversity`` / ``topics.prevalence_by_chapter``). These
tests exercise the analysis function directly with the fixture shapes the
pipeline handler is expected to build, so a future wiring regression fails
here instead of only showing up as a missing chart in a full run.
"""

from __future__ import annotations

import pandas as pd
from book_analyzer.analysis.cognitive import compute_cognitive_texture


def _lexical_fixture() -> dict:
    return {
        "diversity": pd.DataFrame(
            [{"mattr": 0.62, "mtld": 58.0, "ttr": 0.31, "hapax_ratio": 0.4}]
        )
    }


def _topics_fixture() -> dict:
    return {
        "prevalence_by_chapter": pd.DataFrame(
            [
                {"chapter_id": "c1", "topic_id": 0, "count": 10, "share": 0.7},
                {"chapter_id": "c1", "topic_id": 1, "count": 4, "share": 0.3},
                {"chapter_id": "c2", "topic_id": 0, "count": 2, "share": 0.2},
                {"chapter_id": "c2", "topic_id": 1, "count": 8, "share": 0.8},
            ]
        )
    }


def test_cognitive_texture_picks_up_lexical_diversity_fixture() -> None:
    analyses = {"lexical": _lexical_fixture()}

    result = compute_cognitive_texture(analyses, book_id="fixture-book")

    sources = result["meta"]["sources"]
    assert "lexical_diversity" in sources
    assert sources["lexical_diversity"].startswith("lexical.diversity.")

    components = result["components"]
    lex_row = components.loc[components["component"] == "lexical_diversity"].iloc[0]
    assert bool(lex_row["available"]) is True
    assert lex_row["raw_value"] is not None
    assert lex_row["normalized_value"] is not None
    assert result["weights"]["lexical_diversity"] is not None


def test_cognitive_texture_picks_up_topic_mixture_fixture() -> None:
    analyses = {"topics": _topics_fixture()}

    result = compute_cognitive_texture(analyses, book_id="fixture-book")

    sources = result["meta"]["sources"]
    assert sources.get("topic_mixture") == "topics"

    components = result["components"]
    topic_row = components.loc[components["component"] == "topic_mixture"].iloc[0]
    assert bool(topic_row["available"]) is True
    assert topic_row["raw_value"] is not None
    assert topic_row["normalized_value"] is not None
    assert result["weights"]["topic_mixture"] is not None


def test_cognitive_texture_combines_both_fixtures_into_composite() -> None:
    analyses = {"lexical": _lexical_fixture(), "topics": _topics_fixture()}

    result = compute_cognitive_texture(analyses, book_id="fixture-book")

    assert result["composite"] is not None
    assert result["meta"]["status"] == "partial"  # only 2 of 10 components present
    available = {k for k, v in result["weights"].items() if v is not None}
    assert {"lexical_diversity", "topic_mixture"} <= available


def test_cognitive_texture_without_fixtures_leaves_components_unavailable() -> None:
    result = compute_cognitive_texture({}, book_id="fixture-book")

    assert result["composite"] is None
    assert result["meta"]["status"] == "empty"
    components = result["components"]
    lex_row = components.loc[components["component"] == "lexical_diversity"].iloc[0]
    topic_row = components.loc[components["component"] == "topic_mixture"].iloc[0]
    assert bool(lex_row["available"]) is False
    assert bool(topic_row["available"]) is False
