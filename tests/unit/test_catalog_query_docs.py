"""Executable tests for every example SQL query in docs/schemas.md.

Builds a tiny in-memory catalog matching the real DDL, then runs the documented
queries. Failures mean the docs drifted from the schema.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

duckdb = pytest.importorskip("duckdb")

from book_analyzer.corpus.catalog import SCHEMA_SQL  # noqa: E402


def _seed(con) -> None:
    for stmt in SCHEMA_SQL.split(";"):
        s = stmt.strip()
        if s:
            con.execute(s)
    con.execute(
        """
        INSERT INTO books VALUES
        ('b1', 'Book One', 'Author', '/tmp/b1.epub', 'hash', 100, 10, 'en', 'ok')
        """
    )
    con.execute(
        """
        INSERT INTO sentences VALUES
        ('s1', 'b1', 'p1', 'ch1', 0.1, 'It was a bleak and miserable night.', 36, 7),
        ('s2', 'b1', 'p1', 'ch1', 0.2, 'Joyful laughter filled the bright hall.', 38, 6),
        ('s3', 'b1', 'p2', 'ch2', 0.8, 'The pacing quickened near the end.', 34, 6)
        """
    )
    con.execute(
        """
        INSERT INTO sentence_metrics VALUES
        ('s1', 'b1', 'compound', -0.82),
        ('s2', 'b1', 'compound', 0.71),
        ('s1', 'b1', 'entropy', 1.2),
        ('s2', 'b1', 'entropy', 2.4),
        ('s3', 'b1', 'pacing_score', 0.91),
        ('s1', 'b1', 'pacing_score', 0.22)
        """
    )
    con.execute(
        """
        INSERT INTO entities VALUES
        ('e1', 'b1', 's1', 'Scrooge', 'PERSON', 0, 7, 'scrooge')
        """
    )
    con.execute(
        """
        INSERT INTO change_points VALUES
        ('cp1', 'b1', 'sentiment', 0.5, 'ch1', 0.9, 'peak', NULL)
        """
    )
    con.execute(
        """
        INSERT INTO topics VALUES
        ('t1', 'b1', 's2', 0, 0.88, 'assigned', 'ch1')
        """
    )
    con.execute(
        """
        INSERT INTO motifs VALUES
        ('m1', 'b1', 'phrase', 'bleak night', 'o1', 's1', 'ch1', 0.1, 0.7)
        """
    )
    con.execute(
        """
        INSERT INTO book_comparisons VALUES
        ('b1', 'b2', 'stylistic', 0.55, 1.0, 0.55, 'demo'),
        ('b1', 'b2', 'composite', 0.60, 1.0, 0.60, 'demo')
        """
    )


@pytest.fixture()
def con():
    c = duckdb.connect(":memory:")
    _seed(c)
    yield c
    c.close()


def test_most_negative_passages(con) -> None:
    df = con.execute(
        """
        SELECT s.book_id, s.sentence_id, s.chapter_id, s.text, m.value AS compound
        FROM sentence_metrics m
        JOIN sentences s ON s.sentence_id = m.sentence_id
        WHERE m.metric IN ('compound', 'sentiment_compound', 'vader_compound')
          AND m.value <= -0.6
        ORDER BY m.value ASC
        LIMIT 100
        """
    ).df()
    assert not df.empty
    assert float(df.iloc[0]["compound"]) <= -0.6


def test_highest_emotional_entropy(con) -> None:
    df = con.execute(
        """
        SELECT s.book_id, s.sentence_id, s.text, m.value AS emotion_entropy
        FROM sentence_metrics m
        JOIN sentences s ON s.sentence_id = m.sentence_id
        WHERE m.metric IN ('entropy', 'emotion_entropy')
        ORDER BY m.value DESC NULLS LAST
        LIMIT 100
        """
    ).df()
    assert float(df.iloc[0]["emotion_entropy"]) == pytest.approx(2.4)


def test_pacing_extremes(con) -> None:
    df = con.execute(
        """
        SELECT s.book_id, s.sentence_id, s.text, m.value AS pacing_score
        FROM sentence_metrics m
        JOIN sentences s ON s.sentence_id = m.sentence_id
        WHERE m.metric = 'pacing_score'
        ORDER BY m.value DESC NULLS LAST
        LIMIT 50
        """
    ).df()
    assert float(df.iloc[0]["pacing_score"]) == pytest.approx(0.91)


def test_change_points(con) -> None:
    df = con.execute(
        """
        SELECT book_id, change_point_id, signal, position, chapter_id, score, kind
        FROM change_points
        ORDER BY book_id, position
        LIMIT 200
        """
    ).df()
    assert df.iloc[0]["change_point_id"] == "cp1"


def test_entity_mentions(con) -> None:
    df = con.execute(
        """
        SELECT e.book_id, e.sentence_id, e.text AS entity, e.label, s.text AS sentence
        FROM entities e
        LEFT JOIN sentences s ON s.sentence_id = e.sentence_id
        WHERE lower(e.text) LIKE lower(?)
           OR lower(coalesce(e.normalized, '')) LIKE lower(?)
        LIMIT 200
        """,
        ["%scrooge%", "%scrooge%"],
    ).df()
    assert df.iloc[0]["entity"] == "Scrooge"


def test_topic_passages(con) -> None:
    df = con.execute(
        """
        SELECT t.book_id, t.unit_id, t.topic_id, t.probability, t.status, s.text, s.chapter_id
        FROM topics t
        LEFT JOIN sentences s ON s.sentence_id = t.unit_id
        WHERE t.topic_id = ? AND t.status = 'assigned'
        ORDER BY t.probability DESC NULLS LAST
        LIMIT 200
        """,
        [0],
    ).df()
    assert df.iloc[0]["unit_id"] == "s2"


def test_motif_occurrences(con) -> None:
    df = con.execute(
        """
        SELECT motif_id, book_id, kind, label, occurrence_id, sentence_id, chapter_id, position, score
        FROM motifs
        ORDER BY book_id, motif_id
        LIMIT 200
        """
    ).df()
    assert df.iloc[0]["motif_id"] == "m1"


def test_nearest_neighbor_books(con) -> None:
    df = con.execute(
        """
        SELECT book_a, book_b, resemblance_type, weighted_score, explanation
        FROM book_comparisons
        WHERE resemblance_type IN ('stylistic', 'composite')
          AND (book_a = ? OR book_b = ?)
        ORDER BY weighted_score DESC NULLS LAST
        LIMIT 10
        """,
        ["b1", "b1"],
    ).df()
    assert set(df["resemblance_type"]) >= {"stylistic", "composite"}


def test_docs_examples_are_present() -> None:
    text = Path("docs/schemas.md").read_text(encoding="utf-8")
    for needle in (
        "FROM sentence_metrics m",
        "WHERE m.metric IN ('compound'",
        "WHERE m.metric IN ('entropy'",
        "WHERE m.metric = 'pacing_score'",
        "FROM change_points",
        "FROM entities e",
        "FROM topics t",
        "FROM motifs",
        "FROM book_comparisons",
    ):
        assert needle in text, needle
