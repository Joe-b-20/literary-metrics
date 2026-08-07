"""Mechanical and structural measurements of book text.

All outputs are *measurements* (counts, frequencies, distributions).
They do not claim literary quality or intentional structure.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from book_analyzer.analysis._common import (
    SCENE_BREAK_RE,
    TextUnit,
    coefficient_of_variation,
    count_quotation_marks,
    extract_quoted_spans,
    length_normalize,
    normalize_units,
    rolling_mean,
    safe_divide,
    tokenize_words,
    zscore,
)

logger = logging.getLogger(__name__)

PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
WHITESPACE_RE = re.compile(r"\s+")


def analyze_mechanical(
    sentences: Sequence[Any] | None = None,
    *,
    paragraphs: Sequence[Any] | None = None,
    chapters: Sequence[Any] | None = None,
    book_id: str | None = None,
    dense_sparse_z: float = 1.5,
) -> dict[str, Any]:
    """Compute mechanical/structural metrics at sentence/paragraph/chapter/book levels.

    Parameters
    ----------
    sentences :
        Structured sentence units (dicts/dataclasses with text, ids, position).
    paragraphs, chapters :
        Optional higher-level units. If omitted, inferred from sentence metadata.
    book_id :
        Optional book identifier stored in metadata.
    dense_sparse_z :
        Absolute z-score threshold for unusually dense/sparse passages.

    Returns
    -------
    dict
        Keys include ``sentence``, ``paragraph``, ``chapter``, ``book``,
        ``distributions``, ``dense_sparse``, ``punctuation``, ``meta``.
        Values are DataFrames or plain dicts suitable for parquet/JSON.
    """
    units = normalize_units(sentences or [])
    if not units:
        return {
            "sentence": pd.DataFrame(),
            "paragraph": pd.DataFrame(),
            "chapter": pd.DataFrame(),
            "book": pd.DataFrame(),
            "distributions": {},
            "dense_sparse": pd.DataFrame(),
            "punctuation": pd.DataFrame(),
            "meta": {
                "kind": "measurement",
                "status": "empty",
                "book_id": book_id,
                "note": "No sentences provided.",
            },
        }

    sent_rows: list[dict[str, Any]] = []
    punct_counter: Counter[str] = Counter()
    scene_break_count = 0
    dialogue_chars = 0
    total_chars = 0

    for u in units:
        try:
            row, punct, is_scene, dlg_chars = _sentence_metrics(u)
            sent_rows.append(row)
            punct_counter.update(punct)
            scene_break_count += int(is_scene)
            dialogue_chars += dlg_chars
            total_chars += row["n_chars"]
        except Exception as exc:  # noqa: BLE001
            logger.warning("Mechanical metrics failed for %s: %s", u.sentence_id, exc)

    sent_df = pd.DataFrame(sent_rows)
    if sent_df.empty:
        return {
            "sentence": sent_df,
            "paragraph": pd.DataFrame(),
            "chapter": pd.DataFrame(),
            "book": pd.DataFrame(),
            "distributions": {},
            "dense_sparse": pd.DataFrame(),
            "punctuation": pd.DataFrame(),
            "meta": {"kind": "measurement", "status": "failed", "book_id": book_id},
        }

    para_df = _aggregate_level(sent_df, "paragraph_id", paragraphs)
    chap_df = _aggregate_level(sent_df, "chapter_id", chapters)

    word_lengths: list[int] = []
    for text in sent_df["text"].astype(str):
        word_lengths.extend(len(w) for w in tokenize_words(text))
    word_len_arr = np.asarray(word_lengths, dtype=float)

    n_words = int(sent_df["n_words"].sum())
    n_sents = int(len(sent_df))
    n_paras = int(sent_df["paragraph_id"].nunique(dropna=True)) if "paragraph_id" in sent_df else 0
    n_chaps = int(sent_df["chapter_id"].nunique(dropna=True)) if "chapter_id" in sent_df else 0
    n_words_f = float(n_words)

    book_row = {
        "book_id": book_id,
        "n_chars": int(sent_df["n_chars"].sum()),
        "n_tokens": int(sent_df["n_tokens"].sum()),
        "n_words": n_words,
        "n_sentences": n_sents,
        "n_paragraphs": n_paras,
        "n_chapters": n_chaps,
        "n_sections": n_chaps,
        "avg_word_length": float(np.mean(word_len_arr)) if word_len_arr.size else 0.0,
        "median_word_length": float(np.median(word_len_arr)) if word_len_arr.size else 0.0,
        "avg_sentence_words": float(sent_df["n_words"].mean()),
        "median_sentence_words": float(sent_df["n_words"].median()),
        "avg_paragraph_words": float(para_df["n_words"].mean()) if not para_df.empty else 0.0,
        "median_paragraph_words": float(para_df["n_words"].median()) if not para_df.empty else 0.0,
        "avg_chapter_words": float(chap_df["n_words"].mean()) if not chap_df.empty else 0.0,
        "median_chapter_words": float(chap_df["n_words"].median()) if not chap_df.empty else 0.0,
        "dialogue_char_proportion": safe_divide(dialogue_chars, total_chars),
        "dialogue_word_proportion": safe_divide(
            float(sent_df["dialogue_words"].sum()), n_words_f
        ),
        "quotation_density_per_1k_words": length_normalize(
            float(sent_df["n_quotation_marks"].sum()), n_words_f, 1000.0
        ),
        "scene_break_count": scene_break_count,
        "scene_break_freq_per_chapter": safe_divide(scene_break_count, float(n_chaps)),
        "paragraph_break_density_per_1k_words": length_normalize(
            float(max(n_paras - 1, 0)), n_words_f, 1000.0
        ),
        "prop_very_short_sentences": float((sent_df["n_words"] <= 5).mean()),
        "prop_very_long_sentences": float((sent_df["n_words"] >= 40).mean()),
        "chapter_size_cv": (
            coefficient_of_variation(chap_df["n_words"].values) if not chap_df.empty else 0.0
        ),
        # Length-normalized companions (0 when n_words == 0; do not invent a 1-word denom)
        "sentences_per_1k_words": length_normalize(n_sents, n_words_f, 1000.0),
        "paragraphs_per_1k_words": length_normalize(n_paras, n_words_f, 1000.0),
        "scene_breaks_per_1k_words": length_normalize(scene_break_count, n_words_f, 1000.0),
        "kind": "measurement",
    }
    book_df = pd.DataFrame([book_row])

    distributions = {
        "sentence_word_lengths": _distribution_summary(sent_df["n_words"].values),
        "paragraph_word_lengths": _distribution_summary(
            para_df["n_words"].values if not para_df.empty else np.array([])
        ),
        "chapter_word_lengths": _distribution_summary(
            chap_df["n_words"].values if not chap_df.empty else np.array([])
        ),
        "word_char_lengths": _distribution_summary(word_len_arr),
        "whitespace_runs": _whitespace_patterns(sent_df["text"].astype(str).tolist()),
    }

    dense_sparse = _dense_sparse_locations(sent_df, z_thresh=dense_sparse_z)

    punct_df = pd.DataFrame(
        [
            {
                "punctuation": p,
                "count": c,
                "per_1k_words": length_normalize(c, n_words_f, 1000.0),
                "proportion": safe_divide(c, sum(punct_counter.values())),
            }
            for p, c in punct_counter.most_common()
        ]
    )

    # Attach length-normalized sentence metrics
    sent_df = sent_df.copy()
    sent_df["words_per_char"] = sent_df.apply(
        lambda r: safe_divide(r["n_words"], r["n_chars"]), axis=1
    )
    sent_df["punct_per_word"] = sent_df.apply(
        lambda r: safe_divide(r["n_punct"], r["n_words"]), axis=1
    )

    return {
        "sentence": sent_df,
        "paragraph": para_df,
        "chapter": chap_df,
        "book": book_df,
        "distributions": distributions,
        "dense_sparse": dense_sparse,
        "punctuation": punct_df,
        "meta": {
            "kind": "measurement",
            "status": "ok",
            "book_id": book_id,
            "n_sentences": n_sents,
            "interpretation_note": (
                "Dense/sparse locations are statistical outliers relative to this book; "
                "they are not claims about intentional pacing."
            ),
        },
    }


def _sentence_metrics(u: TextUnit) -> tuple[dict[str, Any], Counter[str], bool, int]:
    text = u.text or ""
    words = tokenize_words(text)
    tokens = words  # measurement proxy when no NLP tokenizer is available
    punct = Counter(ch for ch in text if PUNCT_RE.match(ch))
    n_quote = count_quotation_marks(text)
    dlg_spans = extract_quoted_spans(text)
    dlg_chars = sum(len(s) for s in dlg_spans)
    dlg_words = sum(len(tokenize_words(s)) for s in dlg_spans)
    is_scene = bool(SCENE_BREAK_RE.search(text.strip())) or _looks_like_scene_break(text)

    row = {
        "sentence_id": u.sentence_id,
        "paragraph_id": u.paragraph_id,
        "chapter_id": u.chapter_id,
        "position": u.position,
        "char_offset": u.char_offset,
        "text": text,
        "n_chars": len(text),
        "n_tokens": len(tokens),
        "n_words": len(words),
        "n_punct": sum(punct.values()),
        "n_quotation_marks": n_quote,
        "dialogue_chars": dlg_chars,
        "dialogue_words": dlg_words,
        "dialogue_proportion": safe_divide(dlg_chars, len(text)),
        "is_scene_break": is_scene,
        "n_whitespace": sum(1 for ch in text if ch.isspace()),
        "avg_word_length": float(np.mean([len(w) for w in words])) if words else 0.0,
        "kind": "measurement",
    }
    return row, punct, is_scene, dlg_chars


def _looks_like_scene_break(text: str) -> bool:
    t = text.strip()
    if not t:
        return False
    if len(t) <= 8 and re.fullmatch(r"[\*\-–—\.#•·_ ]+", t):
        return True
    return False


def _aggregate_level(
    sent_df: pd.DataFrame,
    id_col: str,
    provided: Sequence[Any] | None,
) -> pd.DataFrame:
    if id_col not in sent_df.columns or sent_df[id_col].isna().all():
        # Fall back to provided units if any
        if provided:
            units = normalize_units(provided)
            rows = []
            for u in units:
                words = tokenize_words(u.text or "")
                rows.append(
                    {
                        id_col: u.sentence_id,
                        "n_chars": len(u.text or ""),
                        "n_tokens": len(words),
                        "n_words": len(words),
                        "n_sentences": 1,
                        "dialogue_words": 0,
                        "n_punct": sum(1 for ch in (u.text or "") if PUNCT_RE.match(ch)),
                        "position": u.position,
                    }
                )
            return pd.DataFrame(rows)
        return pd.DataFrame()

    g = sent_df.groupby(id_col, dropna=False)
    agg = g.agg(
        n_chars=("n_chars", "sum"),
        n_tokens=("n_tokens", "sum"),
        n_words=("n_words", "sum"),
        n_sentences=("sentence_id", "count"),
        dialogue_words=("dialogue_words", "sum"),
        n_punct=("n_punct", "sum"),
        position=("position", "mean"),
        scene_breaks=("is_scene_break", "sum"),
    ).reset_index()
    agg["dialogue_proportion"] = agg.apply(
        lambda r: safe_divide(r["dialogue_words"], r["n_words"]), axis=1
    )
    agg["avg_sentence_words"] = agg.apply(
        lambda r: safe_divide(r["n_words"], r["n_sentences"]), axis=1
    )
    agg["kind"] = "measurement"
    return agg


def _distribution_summary(values: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return {"n": 0}
    qs = np.quantile(arr, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "q05": float(qs[0]),
        "q25": float(qs[1]),
        "q50": float(qs[2]),
        "q75": float(qs[3]),
        "q95": float(qs[4]),
        "histogram": {
            "counts": np.histogram(arr, bins=min(20, max(arr.size, 1)))[0].tolist(),
            "edges": np.histogram(arr, bins=min(20, max(arr.size, 1)))[1].tolist(),
        },
    }


def _whitespace_patterns(texts: list[str]) -> dict[str, Any]:
    runs: list[int] = []
    newlines = 0
    tabs = 0
    for t in texts:
        newlines += t.count("\n")
        tabs += t.count("\t")
        for m in re.finditer(r"\s+", t):
            runs.append(len(m.group(0)))
    return {
        "n_whitespace_runs": len(runs),
        "avg_run_length": float(np.mean(runs)) if runs else 0.0,
        "max_run_length": int(max(runs)) if runs else 0,
        "newline_count": newlines,
        "tab_count": tabs,
    }


def _dense_sparse_locations(sent_df: pd.DataFrame, z_thresh: float = 1.5) -> pd.DataFrame:
    """Locate unusually dense/sparse passages by local word density."""
    if sent_df.empty:
        return pd.DataFrame()
    words = sent_df["n_words"].astype(float).values
    # Density proxy: words per sentence z-score vs local rolling mean
    local = words - rolling_mean(words, window=max(5, min(21, len(words) // 10 or 5)))
    zs = zscore(local)
    rows = []
    for i, z in enumerate(zs):
        if abs(z) < z_thresh:
            continue
        rows.append(
            {
                "sentence_id": sent_df.iloc[i]["sentence_id"],
                "chapter_id": sent_df.iloc[i].get("chapter_id"),
                "position": sent_df.iloc[i].get("position"),
                "n_words": int(sent_df.iloc[i]["n_words"]),
                "z_score": float(z),
                "label": "dense" if z > 0 else "sparse",
                "kind": "measurement",
                "note": "Statistical outlier relative to local rolling mean.",
            }
        )
    return pd.DataFrame(rows)


# Public alias
compute_mechanical = analyze_mechanical
