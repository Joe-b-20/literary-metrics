"""Unit tests for critical measurement fixes (tokenizer, quotes, motifs, change points)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from book_analyzer.analysis._common import (
    count_quotation_marks,
    extract_quoted_spans,
    tokenize_words,
)
from book_analyzer.analysis.change_points import analyze_change_points
from book_analyzer.analysis.dialogue import analyze_dialogue
from book_analyzer.analysis.mechanical import analyze_mechanical
from book_analyzer.analysis.motifs import _blocked_similar_pairs, analyze_motifs

# ---------------------------------------------------------------------------
# 1. Tokenizer curly apostrophe
# ---------------------------------------------------------------------------


def test_tokenize_curly_apostrophe_keeps_contraction() -> None:
    words = tokenize_words("I don’t think so")
    assert words == ["I", "don’t", "think", "so"]
    # Must not split into don / t
    assert "don" not in words
    assert "t" not in words


def test_tokenize_straight_and_curly_apostrophes() -> None:
    straight = tokenize_words("can't won't")
    curly = tokenize_words("can\u2019t won\u2019t")
    assert straight == ["can't", "won't"]
    assert curly == ["can\u2019t", "won\u2019t"]
    assert len(curly) == 2


def test_tokenize_left_single_as_apostrophe_in_contraction() -> None:
    # Rare but seen in some OCR/normalized text
    words = tokenize_words("it\u2018s fine")
    assert len(words) == 2
    assert words[0] == "it\u2018s"


# ---------------------------------------------------------------------------
# 2. Quotation counting
# ---------------------------------------------------------------------------


def test_count_curly_double_quotes() -> None:
    text = "She said, \u201cHello there.\u201d"
    assert count_quotation_marks(text) == 2


def test_count_does_not_treat_midword_apostrophe_as_quote() -> None:
    text = "I don’t know if that’s true."
    # Only mid-word apostrophes; no actual quotation marks
    assert count_quotation_marks(text) == 0


def test_count_straight_doubles_and_ignore_possessive() -> None:
    text = 'The cat\'s "meow" was loud.'
    # One apostrophe in cat's (ignored) + two straight doubles
    assert count_quotation_marks(text) == 2


def test_mechanical_quotation_marks_include_curly() -> None:
    sentences = [
        {"text": "He yelled, \u201cStop!\u201d", "sentence_id": "s0"},
        {"text": "She didn’t answer.", "sentence_id": "s1"},
    ]
    result = analyze_mechanical(sentences)
    sent = result["sentence"]
    assert int(sent.loc[sent["sentence_id"] == "s0", "n_quotation_marks"].iloc[0]) == 2
    assert int(sent.loc[sent["sentence_id"] == "s1", "n_quotation_marks"].iloc[0]) == 0


def test_quoted_spans_skip_apostrophe_inside_curly_dialogue() -> None:
    text = "\u201cI don’t know,\u201d she said."
    spans = extract_quoted_spans(text)
    assert len(spans) == 1
    assert "don’t know" in spans[0]
    # Should not truncate at the apostrophe
    assert spans[0].strip().lower() not in {"i don", "i"}
    assert "know" in spans[0].lower()


def test_dialogue_curly_quotes_and_no_speaker_invention() -> None:
    sentences = [
        {"text": "\u201cHello,\u201d said May.", "sentence_id": "s0", "position": 0.0},
        {"text": "She didn’t reply.", "sentence_id": "s1", "position": 0.5},
    ]
    result = analyze_dialogue(sentences)
    sent = result["sentence"]
    assert bool(sent.loc[sent["sentence_id"] == "s0", "has_dialogue"].iloc[0]) is True
    assert bool(sent.loc[sent["sentence_id"] == "s1", "has_dialogue"].iloc[0]) is False
    # Attribution cues must not invent speaker IDs.
    assert all(v is None or (isinstance(v, float) and pd.isna(v)) for v in sent["speaker_id"])
    assert int(sent.loc[sent["sentence_id"] == "s0", "n_quotation_marks"].iloc[0]) == 2
    assert int(sent.loc[sent["sentence_id"] == "s1", "n_quotation_marks"].iloc[0]) == 0


# ---------------------------------------------------------------------------
# 3. Motifs: no silent 800-cap; truncation is explicit
# ---------------------------------------------------------------------------


def test_semantic_motifs_search_beyond_800_without_silent_cap() -> None:
    n = 900
    rng = np.random.default_rng(0)
    # Mostly random unit vectors
    emb = rng.normal(size=(n, 16))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    # Plant a similar pair near the end (beyond old silent 800 cap)
    emb[850] = emb[860]
    emb[850] = emb[850] / np.linalg.norm(emb[850])
    emb[860] = emb[850].copy()

    units = [{"text": f"Sentence number {i} unique content here.", "sentence_id": f"s{i:04d}"} for i in range(n)]
    result = analyze_motifs(
        units,
        embeddings=emb,
        semantic_threshold=0.99,
        max_semantic_pairs=50,
        min_phrase_count=99,  # suppress lexical noise
    )
    meta = result["meta"]
    assert meta.get("semantic_enabled") is True
    # Must not silently pretend only 800 were searched
    assert "800" not in str(meta.get("limitations", []))
    motifs = result["motifs"]
    if isinstance(motifs, pd.DataFrame) and not motifs.empty:
        sem = motifs[motifs["motif_type"] == "semantic"]
    else:
        sem = [m for m in (motifs or []) if m.get("motif_type") == "semantic"]
        sem = pd.DataFrame(sem)
    assert not sem.empty, "Expected semantic cluster involving indices > 800"
    locs = sem.iloc[0]["locations"]
    sids = {loc["sentence_id"] for loc in locs}
    assert "s0850" in sids and "s0860" in sids


def test_semantic_pair_truncation_is_explicit_in_meta() -> None:
    n = 40
    # All identical → many pairs above threshold; max_pairs forces truncation
    emb = np.ones((n, 8), dtype=float)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    units = [{"text": f"Same theme sentence {i} about rivers.", "sentence_id": f"s{i}"} for i in range(n)]
    result = analyze_motifs(
        units,
        embeddings=emb,
        semantic_threshold=0.9,
        max_semantic_pairs=5,
        min_phrase_count=99,
    )
    meta = result["meta"]
    assert meta.get("truncated") is True
    assert meta.get("status") in {"truncated", "ok_with_limitations"}
    assert meta.get("limitations"), "Expected explicit limitation note"


def test_blocked_pairs_cover_full_n() -> None:
    n = 50
    rng = np.random.default_rng(1)
    emb = rng.normal(size=(n, 16))
    emb[-1] = emb[-2].copy()
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    emb_n = emb / norms
    pairs, _ = _blocked_similar_pairs(emb_n, threshold=0.99, max_pairs=100, block_size=8)
    assert any(i == n - 2 and j == n - 1 for _, i, j in pairs)


# ---------------------------------------------------------------------------
# 4. Change-point density bound
# ---------------------------------------------------------------------------


def test_change_point_important_density_capped_on_noisy_series() -> None:
    n = 600
    rng = np.random.default_rng(42)
    # High-variance independent noise → many weak individual CPs, easy accidental agreement
    signals = {
        f"sig{k}": rng.normal(size=n) for k in range(4)
    }
    sentences = [
        {"text": f"Word count filler sentence {i}.", "sentence_id": f"s{i:04d}", "position": i / (n - 1)}
        for i in range(n)
    ]
    result = analyze_change_points(
        sentences,
        signals=signals,
        window=10,
        z_threshold=1.5,  # permissive individual detection
        proximity=5,
        min_signals_for_important=2,
        important_per_sentences=300,
    )
    combined = result["combined"]
    meta = result["meta"]
    assert "policy" in meta
    assert meta["max_important"] == max(1, n // 300)
    if combined.empty:
        n_important = 0
    else:
        n_important = int((combined["importance"] == "important").sum())
    assert n_important <= meta["max_important"]
    # Must not label ~all combined events as important
    if not combined.empty:
        n_combinedish = int(combined["importance"].isin(["important", "combined"]).sum())
        if n_combinedish >= 5:
            assert n_important < n_combinedish
            assert n_important / n_combinedish < 0.5


def test_change_point_single_signal_never_important() -> None:
    n = 100
    arr = np.concatenate([np.zeros(50), np.ones(50)])
    sentences = [{"text": f"s {i}", "sentence_id": f"s{i}", "position": i / 99} for i in range(n)]
    result = analyze_change_points(
        sentences,
        signals={"only": arr},
        min_signals_for_important=2,
        important_per_sentences=50,
    )
    combined = result["combined"]
    if not combined.empty:
        assert (combined["importance"] != "important").all()


# ---------------------------------------------------------------------------
# spaCy dependency depth (proxy identity bug)
# ---------------------------------------------------------------------------


def test_dep_tree_depth_varies_across_sentences() -> None:
    """spaCy Token proxies break ``is`` identity — depths must use ``.i``.

    A prior bug compared ``token.head is token`` and used ``id(token)`` for
    cycle detection, producing a constant depth of 3.0 for every sentence.
    """
    pytest.importorskip("spacy")
    try:
        import spacy

        nlp = spacy.load("en_core_web_sm")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"spaCy model unavailable: {exc}")

    from book_analyzer.analysis.pos_syntax import analyze_pos_syntax

    sentences = [
        {
            "sentence_id": "s1",
            "paragraph_id": "p1",
            "chapter_id": "c1",
            "position": 0,
            "text": "The cat sat.",
        },
        {
            "sentence_id": "s2",
            "paragraph_id": "p1",
            "chapter_id": "c1",
            "position": 1,
            "text": (
                "Although she knew that he had already left before the storm "
                "arrived, she waited patiently near the door."
            ),
        },
        {
            "sentence_id": "s3",
            "paragraph_id": "p1",
            "chapter_id": "c1",
            "position": 2,
            "text": "Yes.",
        },
    ]
    result = analyze_pos_syntax(sentences, nlp=nlp)
    df = result["sentence"]
    assert "dep_tree_depth_mean" in df.columns
    assert float(df["dep_tree_depth_mean"].std()) > 0.0
    shallow = float(df.loc[df["sentence_id"] == "s3", "dep_tree_depth_mean"].iloc[0])
    deep = float(df.loc[df["sentence_id"] == "s2", "dep_tree_depth_mean"].iloc[0])
    assert shallow < deep
    # Must not be the historical constant-3.0 placeholder.
    assert not (df["dep_tree_depth_mean"] == 3.0).all()
