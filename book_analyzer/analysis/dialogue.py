"""Dialogue and narration texture measurements.

Detects quoted speech heuristically. Does not invent speaker identities.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from book_analyzer.analysis._common import (
    count_quotation_marks,
    extract_quoted_spans,
    normalize_units,
    safe_divide,
    tokenize_words,
)

logger = logging.getLogger(__name__)

# Attribution cues near quotes (measurement aid; not speaker IDs)
ATTRIBUTION_RE = re.compile(
    r"\b(said|asked|replied|answered|whispered|shouted|cried|muttered|"
    r"exclaimed|continued|added|remarked|observed|began|interrupted)\b",
    re.IGNORECASE,
)


def analyze_dialogue(
    sentences: Sequence[Any] | None = None,
    *,
    book_id: str | None = None,
    stretch_min_sentences: int = 4,
    dialogue_stretch_threshold: float = 0.6,
) -> dict[str, Any]:
    """Detect quoted speech and compute dialogue/narration metrics.

    Speakers are never invented. Turn changes are flagged only when quotation
    boundaries suggest a possible turn (low confidence).
    """
    units = normalize_units(sentences or [])
    if not units:
        return _empty(book_id)

    rows: list[dict[str, Any]] = []
    for u in units:
        try:
            rows.append(_sentence_dialogue(u))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Dialogue analysis failed for %s: %s", u.sentence_id, exc)
            rows.append(
                {
                    "sentence_id": u.sentence_id,
                    "paragraph_id": u.paragraph_id,
                    "chapter_id": u.chapter_id,
                    "position": u.position,
                    "has_dialogue": False,
                    "n_quote_spans": 0,
                    "n_quotation_marks": 0,
                    "dialogue_words": 0,
                    "narration_words": 0,
                    "n_words": 0,
                    "dialogue_word_ratio": 0.0,
                    "dialogue_char_ratio": 0.0,
                    "avg_turn_length_words": 0.0,
                    "has_attribution_cue": False,
                    "exclamation_count": 0,
                    "question_count": 0,
                    "ellipsis_count": 0,
                    "quote_spans": [],
                    "possible_turn_change": False,
                    "opens_with_quote": False,
                    "speaker_id": None,
                    "error": str(exc),
                    "kind": "measurement",
                }
            )

    sent_df = pd.DataFrame(rows)
    sent_df = _flag_turn_changes(sent_df)

    para_df = _paragraph_agg(sent_df)
    chap_df = _chapter_agg(sent_df)
    stretches = _stretches(
        sent_df,
        min_len=stretch_min_sentences,
        dialogue_threshold=dialogue_stretch_threshold,
    )
    book_df = _book_summary(sent_df, book_id)

    return {
        "sentence": sent_df,
        "paragraph": para_df,
        "chapter": chap_df,
        "stretches": stretches,
        "book": book_df,
        "meta": {
            "kind": "measurement",
            "status": "ok",
            "book_id": book_id,
            "speaker_policy": (
                "Speakers are not invented. possible_turn_change is a low-confidence "
                "heuristic based on quotation boundaries, not speaker identity."
            ),
            "limitation": (
                "Quote detection uses paired quotation marks only (unclosed openers "
                "are ignored to avoid inch-mark / unpaired-glyph false positives). "
                "It may miss nested or unconventional dialogue and may flag narration "
                "that uses quotation marks. Straight single-quoted dialogue is not detected."
            ),
        },
    }


def compute_dialogue(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return analyze_dialogue(*args, **kwargs)


def _sentence_dialogue(u: Any) -> dict[str, Any]:
    text = u.text or ""
    spans = _extract_quotes(text)
    words = tokenize_words(text)
    dlg_words = sum(len(tokenize_words(s)) for s in spans)
    n_words = len(words)
    n_quote_marks = count_quotation_marks(text)
    has_dialogue = len(spans) > 0 and dlg_words > 0
    has_attribution = bool(ATTRIBUTION_RE.search(text))
    # Punctuation patterns often associated with dialogue
    excl = text.count("!")
    qmark = text.count("?")
    ellipsis = text.count("...") + text.count("…")

    return {
        "sentence_id": u.sentence_id,
        "paragraph_id": u.paragraph_id,
        "chapter_id": u.chapter_id,
        "position": u.position,
        "has_dialogue": has_dialogue,
        "n_quote_spans": len(spans),
        "n_quotation_marks": n_quote_marks,
        "dialogue_words": dlg_words,
        "narration_words": max(n_words - dlg_words, 0),
        "n_words": n_words,
        "dialogue_word_ratio": safe_divide(dlg_words, max(n_words, 1)),
        "dialogue_char_ratio": safe_divide(sum(len(s) for s in spans), max(len(text), 1)),
        "avg_turn_length_words": float(np.mean([len(tokenize_words(s)) for s in spans]))
        if spans
        else 0.0,
        "has_attribution_cue": has_attribution,
        "exclamation_count": excl,
        "question_count": qmark,
        "ellipsis_count": ellipsis,
        "quote_spans": spans,  # may be large; useful for evidence
        "possible_turn_change": False,  # filled later
        "opens_with_quote": _opens_with_quote(text),
        "speaker_id": None,  # never invented
        "kind": "measurement",
    }


def _opens_with_quote(text: str) -> bool:
    """True when stripped text begins with a quotation mark (turn-open cue)."""
    t = (text or "").lstrip()
    if not t:
        return False
    return t[0] in "\"\u201c\u2018«「『'"


def _extract_quotes(text: str) -> list[str]:
    """Quoted spans via paired marks only.

    Unclosed extraction is intentionally disabled: ``allow_unclosed=True``
    treats inch marks (e.g. ``5' 10"``) and similar unpaired glyphs as
    dialogue and swallows the remainder of the sentence.
    """
    return extract_quoted_spans(text or "", allow_unclosed=False)


def _flag_turn_changes(df: pd.DataFrame) -> pd.DataFrame:
    """Flag possible turn changes when a new quote opens after dialogue."""
    if df.empty:
        return df
    out = df.sort_values("position").reset_index(drop=True)
    flags = [False] * len(out)
    for i in range(1, len(out)):
        if not (bool(out.iloc[i]["has_dialogue"]) and bool(out.iloc[i - 1]["has_dialogue"])):
            continue
        # Only flag when the current sentence opens with a quote — a weak
        # turn-boundary cue. Attribution-led lines ("She said, …") are not turns.
        if bool(out.iloc[i].get("opens_with_quote", False)):
            flags[i] = True
    out["possible_turn_change"] = flags
    out["possible_turn_change_confidence"] = [
        "low" if f else "none" for f in flags
    ]
    return out


def _paragraph_agg(sent_df: pd.DataFrame) -> pd.DataFrame:
    if "paragraph_id" not in sent_df.columns or sent_df["paragraph_id"].isna().all():
        return pd.DataFrame()
    g = sent_df.groupby("paragraph_id", dropna=False)
    out = g.agg(
        n_sentences=("sentence_id", "count"),
        dialogue_words=("dialogue_words", "sum"),
        narration_words=("narration_words", "sum"),
        n_words=("n_words", "sum"),
        dialogue_sentence_count=("has_dialogue", "sum"),
        position=("position", "mean"),
    ).reset_index()
    out["dialogue_word_ratio"] = out.apply(
        lambda r: safe_divide(r["dialogue_words"], max(r["n_words"], 1)), axis=1
    )
    out["is_dialogue_paragraph"] = out["dialogue_word_ratio"] >= 0.5
    out["kind"] = "measurement"
    return out


def _chapter_agg(sent_df: pd.DataFrame) -> pd.DataFrame:
    if "chapter_id" not in sent_df.columns:
        return pd.DataFrame()
    g = sent_df.groupby("chapter_id", dropna=False)
    out = g.agg(
        n_sentences=("sentence_id", "count"),
        dialogue_words=("dialogue_words", "sum"),
        narration_words=("narration_words", "sum"),
        n_words=("n_words", "sum"),
        dialogue_sentence_count=("has_dialogue", "sum"),
        quotation_marks=("n_quotation_marks", "sum"),
        avg_turn_length_words=("avg_turn_length_words", "mean"),
        possible_turn_changes=("possible_turn_change", "sum"),
        position=("position", "mean"),
    ).reset_index()
    out["dialogue_word_ratio"] = out.apply(
        lambda r: safe_divide(r["dialogue_words"], max(r["n_words"], 1)), axis=1
    )
    out["dialogue_sentence_ratio"] = out.apply(
        lambda r: safe_divide(r["dialogue_sentence_count"], max(r["n_sentences"], 1)),
        axis=1,
    )
    out["quotation_density_per_1k_words"] = out.apply(
        lambda r: safe_divide(r["quotation_marks"], max(r["n_words"], 1)) * 1000.0,
        axis=1,
    )
    out["kind"] = "measurement"
    return out


def _stretches(
    sent_df: pd.DataFrame,
    *,
    min_len: int,
    dialogue_threshold: float,
) -> pd.DataFrame:
    if sent_df.empty:
        return pd.DataFrame()
    df = sent_df.sort_values("position").reset_index(drop=True)
    if "dialogue_word_ratio" not in df.columns:
        return pd.DataFrame()
    ratios = df["dialogue_word_ratio"].fillna(0).tolist()
    labels = ["dialogue" if r >= dialogue_threshold else "narration" for r in ratios]
    rows = []
    i = 0
    while i < len(labels):
        j = i + 1
        while j < len(labels) and labels[j] == labels[i]:
            j += 1
        if j - i >= min_len:
            rows.append(
                {
                    "stretch_type": labels[i],
                    "start_index": i,
                    "end_index": j - 1,
                    "n_sentences": j - i,
                    "start_sentence_id": df.iloc[i]["sentence_id"],
                    "end_sentence_id": df.iloc[j - 1]["sentence_id"],
                    "start_position": float(df.iloc[i]["position"]),
                    "end_position": float(df.iloc[j - 1]["position"]),
                    "mean_dialogue_ratio": float(np.mean(ratios[i:j])),
                    "kind": "measurement",
                }
            )
        i = j
    return pd.DataFrame(rows)


def _book_summary(sent_df: pd.DataFrame, book_id: str | None) -> pd.DataFrame:
    n_words = int(sent_df["n_words"].sum()) if "n_words" in sent_df else 0
    dlg = int(sent_df["dialogue_words"].sum()) if "dialogue_words" in sent_df else 0
    narr = int(sent_df["narration_words"].sum()) if "narration_words" in sent_df else 0
    return pd.DataFrame(
        [
            {
                "book_id": book_id,
                "n_sentences": int(len(sent_df)),
                "dialogue_words": dlg,
                "narration_words": narr,
                "dialogue_to_narration_ratio": safe_divide(dlg, max(narr, 1)),
                "dialogue_word_proportion": safe_divide(dlg, max(n_words, 1)),
                "dialogue_sentence_proportion": float(sent_df["has_dialogue"].mean())
                if "has_dialogue" in sent_df
                else 0.0,
                "avg_dialogue_turn_length_words": float(
                    sent_df.loc[sent_df["has_dialogue"], "avg_turn_length_words"].mean()
                )
                if "has_dialogue" in sent_df and sent_df["has_dialogue"].any()
                else 0.0,
                "quotation_density_per_1k_words": safe_divide(
                    float(sent_df["n_quotation_marks"].sum()), max(n_words, 1)
                )
                * 1000.0
                if "n_quotation_marks" in sent_df
                else 0.0,
                "kind": "measurement",
            }
        ]
    )


def _empty(book_id: str | None) -> dict[str, Any]:
    return {
        "sentence": pd.DataFrame(),
        "paragraph": pd.DataFrame(),
        "chapter": pd.DataFrame(),
        "stretches": pd.DataFrame(),
        "book": pd.DataFrame(),
        "meta": {"kind": "measurement", "status": "empty", "book_id": book_id},
    }
