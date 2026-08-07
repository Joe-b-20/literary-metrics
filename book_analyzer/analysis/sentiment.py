"""Sentence-level sentiment analysis with VADER-style scores.

Aggregates to paragraph/chapter/book and produces trajectories, extremes,
volatility, and turning points. Never reduces a book to a single sentiment label.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from book_analyzer.analysis._common import (
    aggregate_by,
    local_extrema,
    normalize_units,
    rolling_mean,
    turning_points,
    volatility,
)
from book_analyzer.text.language import DEFAULT_MIN_CONFIDENCE, english_gate

logger = logging.getLogger(__name__)


def analyze_sentiment(
    sentences: Sequence[Any] | None = None,
    *,
    book_id: str | None = None,
    smooth_window: int = 11,
    turning_min_delta: float = 0.2,
    sustained_threshold: float = 0.2,
    sustained_min_run: int = 5,
    language: str | None = None,
    language_confidence: float | None = None,
    language_status: str | None = None,
    min_language_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> dict[str, Any]:
    """Compute VADER pos/neu/neg/compound per sentence and aggregates.

    VADER's lexicon is English-only. When ``language_status`` is provided
    (i.e. language detection ran upstream) and the detected language is not
    confidently English, sentiment is marked unavailable rather than being
    silently computed on unsupported text. Callers that omit
    the language arguments entirely (e.g. direct unit tests) keep the
    historical English-assumed behavior.

    Returns multiple views — never a single book-level sentiment label.
    """
    if language is not None or language_status is not None:
        allowed, reason = english_gate(
            language,
            language_confidence,
            status=language_status,
            min_confidence=min_language_confidence,
        )
        if not allowed:
            return _unavailable(book_id, reason, language=language, language_confidence=language_confidence)

    units = normalize_units(sentences or [])
    if not units:
        return _empty(book_id)

    analyzer = _get_vader()
    if analyzer is None:
        return {
            "sentence": pd.DataFrame(),
            "paragraph": pd.DataFrame(),
            "chapter": pd.DataFrame(),
            "book_summary": pd.DataFrame(),
            "trajectory": pd.DataFrame(),
            "extremes": pd.DataFrame(),
            "turning_points": pd.DataFrame(),
            "sustained_regions": pd.DataFrame(),
            "meta": {
                "kind": "measurement",
                "status": "unavailable",
                "book_id": book_id,
                "reason": "vaderSentiment is not installed.",
            },
        }

    rows: list[dict[str, Any]] = []
    for u in units:
        try:
            scores = analyzer.polarity_scores(u.text or "")
            rows.append(
                {
                    "sentence_id": u.sentence_id,
                    "paragraph_id": u.paragraph_id,
                    "chapter_id": u.chapter_id,
                    "position": u.position,
                    "pos": float(scores["pos"]),
                    "neu": float(scores["neu"]),
                    "neg": float(scores["neg"]),
                    "compound": float(scores["compound"]),
                    "kind": "measurement",
                }
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Sentiment failed for %s: %s", u.sentence_id, exc)
            rows.append(
                {
                    "sentence_id": u.sentence_id,
                    "paragraph_id": u.paragraph_id,
                    "chapter_id": u.chapter_id,
                    "position": u.position,
                    "pos": np.nan,
                    "neu": np.nan,
                    "neg": np.nan,
                    "compound": np.nan,
                    "error": str(exc),
                    "kind": "measurement",
                }
            )

    sent_df = pd.DataFrame(rows)
    value_cols = ["pos", "neu", "neg", "compound"]

    para_df = aggregate_by(sent_df, ["paragraph_id"], value_cols, how="mean")
    chap_df = aggregate_by(sent_df, ["chapter_id"], value_cols, how="mean")
    if not chap_df.empty and "compound" in chap_df:
        chap_df = chap_df.sort_values("chapter_id").reset_index(drop=True)
        chap_df["compound_delta_vs_prev"] = chap_df["compound"].diff()

    # Book-level *distributional* summary — not a single label
    compounds = sent_df["compound"].dropna().to_numpy()
    def _nanmean_col(col: str) -> float:
        if col not in sent_df or sent_df[col].dropna().empty:
            return 0.0
        return float(np.nanmean(sent_df[col].to_numpy()))

    book_summary = pd.DataFrame(
        [
            {
                "book_id": book_id,
                "n_sentences": int(len(sent_df)),
                "compound_mean": float(np.nanmean(compounds)) if len(compounds) else 0.0,
                "compound_median": float(np.nanmedian(compounds)) if len(compounds) else 0.0,
                "compound_std": float(np.nanstd(compounds)) if len(compounds) else 0.0,
                "compound_min": float(np.nanmin(compounds)) if len(compounds) else 0.0,
                "compound_max": float(np.nanmax(compounds)) if len(compounds) else 0.0,
                "pos_mean": _nanmean_col("pos"),
                "neu_mean": _nanmean_col("neu"),
                "neg_mean": _nanmean_col("neg"),
                "volatility": volatility(compounds),
                "frac_positive_compound": float(np.mean(compounds > 0.05)) if len(compounds) else 0.0,
                "frac_negative_compound": float(np.mean(compounds < -0.05)) if len(compounds) else 0.0,
                "frac_neutral_compound": float(np.mean(np.abs(compounds) <= 0.05))
                if len(compounds)
                else 0.0,
                "kind": "measurement",
                "note": (
                    "Book summary is distributional. Do not treat compound_mean "
                    "as the book's sentiment label."
                ),
            }
        ]
    )

    # Position-normalized trajectory
    traj = sent_df[["sentence_id", "chapter_id", "position", "compound", "pos", "neu", "neg"]].copy()
    traj = traj.sort_values("position").reset_index(drop=True)
    traj["compound_smoothed"] = rolling_mean(
        traj["compound"].fillna(0.0).tolist(), window=smooth_window
    )
    traj["compound_unsmoothed"] = traj["compound"]
    traj["kind"] = "measurement"

    extrema = local_extrema(traj["compound_smoothed"].tolist(), order=max(2, smooth_window // 4))
    extreme_rows = []
    for kind, indices in extrema.items():
        for idx in indices:
            extreme_rows.append(
                {
                    "index": idx,
                    "sentence_id": traj.iloc[idx]["sentence_id"],
                    "position": traj.iloc[idx]["position"],
                    "compound_smoothed": float(traj.iloc[idx]["compound_smoothed"]),
                    "extreme_type": "peak" if kind == "peaks" else "trough",
                    "kind": "measurement",
                }
            )
    extremes_df = pd.DataFrame(extreme_rows)

    tp = turning_points(
        traj["compound_smoothed"].tolist(), min_delta=turning_min_delta
    )
    tp_rows = []
    for t in tp:
        i = t["index"]
        tp_rows.append(
            {
                **t,
                "sentence_id": traj.iloc[i]["sentence_id"],
                "position": float(traj.iloc[i]["position"]),
                "chapter_id": traj.iloc[i].get("chapter_id"),
            }
        )
    turning_df = pd.DataFrame(tp_rows)

    sustained_df = _sustained_regions(
        traj,
        threshold=sustained_threshold,
        min_run=sustained_min_run,
    )

    return {
        "sentence": sent_df,
        "paragraph": para_df,
        "chapter": chap_df,
        "book_summary": book_summary,
        "trajectory": traj,
        "extremes": extremes_df,
        "turning_points": turning_df,
        "sustained_regions": sustained_df,
        "meta": {
            "kind": "measurement",
            "status": "ok",
            "book_id": book_id,
            "model": "vaderSentiment.SentimentIntensityAnalyzer",
            "smooth_window": smooth_window,
            "interpretation_note": (
                "Trajectories and turning points are measured patterns; "
                "they are not claims about authorial intent."
            ),
        },
    }


def compute_sentiment(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return analyze_sentiment(*args, **kwargs)


def _get_vader() -> Any | None:
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

        return SentimentIntensityAnalyzer()
    except Exception as exc:  # noqa: BLE001 — optional dep; degrade to unavailable
        logger.warning("vaderSentiment not available: %s", exc)
        return None


def _sustained_regions(
    traj: pd.DataFrame,
    *,
    threshold: float,
    min_run: int,
) -> pd.DataFrame:
    if traj.empty:
        return pd.DataFrame()
    vals = traj["compound_smoothed"].tolist()
    regions: list[dict[str, Any]] = []
    i = 0
    n = len(vals)
    while i < n:
        sign = 1 if vals[i] >= threshold else (-1 if vals[i] <= -threshold else 0)
        if sign == 0:
            i += 1
            continue
        j = i + 1
        while j < n:
            s2 = 1 if vals[j] >= threshold else (-1 if vals[j] <= -threshold else 0)
            if s2 != sign:
                break
            j += 1
        if j - i >= min_run:
            regions.append(
                {
                    "start_index": i,
                    "end_index": j - 1,
                    "start_position": float(traj.iloc[i]["position"]),
                    "end_position": float(traj.iloc[j - 1]["position"]),
                    "start_sentence_id": traj.iloc[i]["sentence_id"],
                    "end_sentence_id": traj.iloc[j - 1]["sentence_id"],
                    "polarity": "positive" if sign > 0 else "negative",
                    "mean_compound": float(np.mean(vals[i:j])),
                    "length_sentences": j - i,
                    "kind": "measurement",
                }
            )
        i = j
    return pd.DataFrame(regions)


def _empty(book_id: str | None) -> dict[str, Any]:
    return {
        "sentence": pd.DataFrame(),
        "paragraph": pd.DataFrame(),
        "chapter": pd.DataFrame(),
        "book_summary": pd.DataFrame(),
        "trajectory": pd.DataFrame(),
        "extremes": pd.DataFrame(),
        "turning_points": pd.DataFrame(),
        "sustained_regions": pd.DataFrame(),
        "meta": {"kind": "measurement", "status": "empty", "book_id": book_id},
    }


def _unavailable(
    book_id: str | None,
    reason: str | None,
    *,
    language: str | None = None,
    language_confidence: float | None = None,
) -> dict[str, Any]:
    return {
        "sentence": pd.DataFrame(),
        "paragraph": pd.DataFrame(),
        "chapter": pd.DataFrame(),
        "book_summary": pd.DataFrame(),
        "trajectory": pd.DataFrame(),
        "extremes": pd.DataFrame(),
        "turning_points": pd.DataFrame(),
        "sustained_regions": pd.DataFrame(),
        "meta": {
            "kind": "measurement",
            "status": "unavailable",
            "book_id": book_id,
            "reason": reason or "Sentiment (VADER) is English-only and was not applied.",
            "language": language,
            "language_confidence": language_confidence,
        },
    }
