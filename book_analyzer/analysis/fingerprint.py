"""Multidimensional stylistic fingerprint.

Length-normalized, inspectable, and reproducible. Each dimension is documented.
Does not reduce literary quality to a single number.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from book_analyzer.analysis._common import (
    coefficient_of_variation,
    normalize_units,
    safe_divide,
    tokenize_words,
)

logger = logging.getLogger(__name__)

# Dimension definitions: name -> documentation
DIMENSION_DOCS: dict[str, str] = {
    "mean_sentence_length": "Mean words per sentence (raw).",
    "sentence_length_cv": "Coefficient of variation of sentence length (std/mean).",
    "mean_paragraph_length": "Mean words per paragraph when paragraph_id available.",
    "lexical_ttr": "Type-token ratio (length-sensitive; also store MATTR separately).",
    "lexical_mattr": "Moving-average TTR (more length-resistant).",
    "function_word_rate": "Function-word tokens per token.",
    "punctuation_rate": "Punctuation characters per word.",
    "dialogue_proportion": "Dialogue words / total words.",
    "syntax_depth_mean": "Mean dependency-tree depth.",
    "clause_density_mean": "Mean clause density.",
    "pronoun_rate": "Pronoun tokens per token (from POS or lexical).",
    "pos_noun_prop": "Noun+PROPN proportion of tokens.",
    "pos_verb_prop": "VERB proportion of tokens.",
    "pos_adj_prop": "ADJ proportion of tokens.",
    "emotion_range": "Std of emotion intensity across sentences.",
    "emotion_entropy_mean": "Mean per-sentence emotion entropy.",
    "sentiment_volatility": "Volatility of VADER compound trajectory.",
    "pacing_mean": "Mean composite pacing score.",
    "pacing_volatility": "Volatility of pacing score.",
    "scene_break_rate": "Scene breaks per 1k words.",
    "fragment_rate": "Proportion of sentences flagged as fragments.",
    "passive_rate": "Proportion of passive sentences.",
    "negation_rate": "Negation markers per 1k tokens.",
    "modal_rate": "Modal verbs per 1k tokens.",
}


def analyze_fingerprint(
    sentences: Sequence[Any] | None = None,
    *,
    book_id: str | None = None,
    mechanical: Mapping[str, Any] | None = None,
    lexical: Mapping[str, Any] | None = None,
    pos_syntax: Mapping[str, Any] | None = None,
    sentiment: Mapping[str, Any] | None = None,
    emotion: Mapping[str, Any] | None = None,
    dialogue: Mapping[str, Any] | None = None,
    pacing: Mapping[str, Any] | None = None,
    extra_dimensions: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Build a stylistic fingerprint from upstream analysis outputs.

    Prefer passing completed analysis dicts; falls back to computing lightweight
    proxies from raw sentences when auxiliaries are missing.
    """
    units = normalize_units(sentences or [])
    dims: dict[str, float | None] = {k: None for k in DIMENSION_DOCS}
    sources: dict[str, str] = {}

    if units:
        lengths = [len(tokenize_words(u.text or "")) for u in units]
        dims["mean_sentence_length"] = float(np.mean(lengths)) if lengths else 0.0
        dims["sentence_length_cv"] = coefficient_of_variation(lengths)
        sources["mean_sentence_length"] = "sentences"
        sources["sentence_length_cv"] = "sentences"
        punct = sum(
            sum(1 for ch in (u.text or "") if not ch.isalnum() and not ch.isspace())
            for u in units
        )
        n_words = sum(lengths)
        dims["punctuation_rate"] = safe_divide(punct, float(n_words))
        sources["punctuation_rate"] = "sentences"

        if any(u.paragraph_id for u in units):
            para_words: dict[str, int] = {}
            for u, lw in zip(units, lengths):
                pid = u.paragraph_id or "_none"
                para_words[pid] = para_words.get(pid, 0) + lw
            dims["mean_paragraph_length"] = float(np.mean(list(para_words.values())))
            sources["mean_paragraph_length"] = "sentences"

    mech_book = _book_frame(mechanical)
    if not mech_book.empty:
        row = mech_book.iloc[0]
        if "avg_sentence_words" in row and pd.notna(row["avg_sentence_words"]):
            if dims["mean_sentence_length"] is None:
                dims["mean_sentence_length"] = float(row["avg_sentence_words"])
                sources["mean_sentence_length"] = "mechanical.book"
        if "dialogue_word_proportion" in row and pd.notna(row["dialogue_word_proportion"]):
            dims["dialogue_proportion"] = float(row["dialogue_word_proportion"])
            sources["dialogue_proportion"] = "mechanical.book"
        if "scene_breaks_per_1k_words" in row and pd.notna(row["scene_breaks_per_1k_words"]):
            dims["scene_break_rate"] = float(row["scene_breaks_per_1k_words"])
            sources["scene_break_rate"] = "mechanical.book"

    mech_sent = _sentence_frame(mechanical)
    if not mech_sent.empty and "n_words" in mech_sent.columns:
        if dims["mean_sentence_length"] is None:
            dims["mean_sentence_length"] = float(mech_sent["n_words"].mean())
            sources["mean_sentence_length"] = "mechanical.sentence"
        if dims["sentence_length_cv"] is None:
            dims["sentence_length_cv"] = coefficient_of_variation(mech_sent["n_words"].tolist())
            sources["sentence_length_cv"] = "mechanical.sentence"
        if dims["punctuation_rate"] is None and "n_punct" in mech_sent.columns:
            dims["punctuation_rate"] = safe_divide(
                float(mech_sent["n_punct"].sum()), float(mech_sent["n_words"].sum())
            )
            sources["punctuation_rate"] = "mechanical.sentence"
        if dims["mean_paragraph_length"] is None and "paragraph_id" in mech_sent.columns:
            para = mech_sent.groupby("paragraph_id", dropna=False)["n_words"].sum()
            if len(para):
                dims["mean_paragraph_length"] = float(para.mean())
                sources["mean_paragraph_length"] = "mechanical.sentence"

    lex_div = _first_frame(lexical, "diversity")
    if not lex_div.empty:
        row = lex_div.iloc[0]
        if "ttr" in row:
            dims["lexical_ttr"] = float(row["ttr"])
            sources["lexical_ttr"] = "lexical.diversity"
        if "mattr" in row:
            dims["lexical_mattr"] = float(row["mattr"])
            sources["lexical_mattr"] = "lexical.diversity"
    style = _first_frame(lexical, "style_markers")
    if not style.empty and "category" in style.columns:
        for cat, dim in (("negation", "negation_rate"), ("modal", "modal_rate")):
            sub = style[style["category"] == cat]
            if not sub.empty and "per_1k_tokens" in sub.columns:
                dims[dim] = float(sub.iloc[0]["per_1k_tokens"])
                sources[dim] = "lexical.style_markers"
    fw = _first_frame(lexical, "function_words")
    if not fw.empty and "proportion" in fw.columns:
        dims["function_word_rate"] = float(fw["proportion"].sum())
        sources["function_word_rate"] = "lexical.function_words"

    pos_book = _book_frame(pos_syntax)
    if not pos_book.empty:
        row = pos_book.iloc[0]
        mapping = {
            "dep_tree_depth_mean": "syntax_depth_mean",
            "clause_density_mean": "clause_density_mean",
            "fragment_rate": "fragment_rate",
            "passive_rate": "passive_rate",
            "noun_density_mean": "pos_noun_prop",
            "verb_density_mean": "pos_verb_prop",
            "adj_density_mean": "pos_adj_prop",
        }
        for src, dest in mapping.items():
            if src in row and pd.notna(row[src]):
                dims[dest] = float(row[src])
                sources[dest] = "pos_syntax.book"
        if "pos_PRON_prop" in row:
            dims["pronoun_rate"] = float(row["pos_PRON_prop"])
            sources["pronoun_rate"] = "pos_syntax.book"

    sent_sum = _first_frame(sentiment, "book_summary")
    if not sent_sum.empty and "volatility" in sent_sum.columns:
        dims["sentiment_volatility"] = float(sent_sum.iloc[0]["volatility"])
        sources["sentiment_volatility"] = "sentiment.book_summary"

    emo_sum = _first_frame(emotion, "book_summary")
    if not emo_sum.empty:
        row = emo_sum.iloc[0]
        if "intensity_volatility" in row:
            dims["emotion_range"] = float(row["intensity_volatility"])
            sources["emotion_range"] = "emotion.book_summary"
        if "entropy_mean" in row:
            dims["emotion_entropy_mean"] = float(row["entropy_mean"])
            sources["emotion_entropy_mean"] = "emotion.book_summary"

    dlg_book = _book_frame(dialogue)
    if not dlg_book.empty and "dialogue_word_proportion" in dlg_book.columns:
        dims["dialogue_proportion"] = float(dlg_book.iloc[0]["dialogue_word_proportion"])
        sources["dialogue_proportion"] = "dialogue.book"

    pac_book = _book_frame(pacing)
    if not pac_book.empty:
        row = pac_book.iloc[0]
        if "pacing_mean" in row:
            dims["pacing_mean"] = float(row["pacing_mean"])
            sources["pacing_mean"] = "pacing.book"
        if "pacing_volatility" in row:
            dims["pacing_volatility"] = float(row["pacing_volatility"])
            sources["pacing_volatility"] = "pacing.book"

    dim_docs = dict(DIMENSION_DOCS)
    if extra_dimensions:
        for k, v in extra_dimensions.items():
            dims[k] = float(v)
            sources[k] = "extra_dimensions"
            if k not in dim_docs:
                dim_docs[k] = "User-supplied extra dimension."

    length_norm = {
        "mean_sentence_length_per_book": dims.get("mean_sentence_length"),
        "dialogue_proportion": dims.get("dialogue_proportion"),
        "punctuation_rate": dims.get("punctuation_rate"),
        "scene_break_rate": dims.get("scene_break_rate"),
    }

    vector_names = sorted(
        k
        for k, v in dims.items()
        if v is not None and isinstance(v, (int, float)) and np.isfinite(v)
    )
    vector = np.asarray([float(dims[k]) for k in vector_names], dtype=float)  # type: ignore[arg-type]
    scaled = np.sign(vector) * np.sqrt(np.abs(vector)) if vector.size else vector

    payload_for_hash = {
        "dimensions": {k: dims[k] for k in vector_names},
        "docs_version": "fingerprint_v1",
    }
    digest = hashlib.sha256(
        json.dumps(payload_for_hash, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:16]

    def _dim_available(v: float | None) -> bool:
        return v is not None and isinstance(v, (int, float)) and bool(np.isfinite(v))

    dim_df = pd.DataFrame(
        [
            {
                "dimension": k,
                "value": dims.get(k),
                "source": sources.get(k),
                "documentation": dim_docs.get(k, ""),
                "available": _dim_available(dims.get(k)),
                "kind": "measurement",
            }
            for k in dim_docs
        ]
    )

    vector_df = pd.DataFrame(
        [
            {
                "dimension": name,
                "value": float(dims[name]),  # type: ignore[arg-type]
                "scaled_sqrt": float(scaled[i]),
            }
            for i, name in enumerate(vector_names)
        ]
    )

    status = "ok" if vector_names else "empty"
    return {
        "dimensions": dim_df,
        "vector": vector_df,
        "profile": pd.DataFrame(
            [
                {
                    "book_id": book_id,
                    "n_dimensions_available": int(len(vector_names)),
                    "n_dimensions_defined": int(len(dim_docs)),
                    "fingerprint_hash": digest,
                    "docs_version": "fingerprint_v1",
                    "kind": "measurement",
                    "note": (
                        "Fingerprint is a multidimensional profile, not a quality score."
                    ),
                }
            ]
        ),
        "dimension_docs": dim_docs,
        "length_normalized": length_norm,
        "meta": {
            "kind": "measurement",
            "status": status,
            "book_id": book_id,
            "reproducibility": {
                "docs_version": "fingerprint_v1",
                "fingerprint_hash": digest,
                "sources": sources,
            },
        },
    }


def compute_fingerprint(
    analyses: Mapping[str, Any] | Sequence[Any] | None = None,
    *,
    book_id: str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Build fingerprint from an analyses dict (pipeline) or legacy kwargs.

    When ``analyses`` is a mapping of analysis results (keys like ``mechanical``,
    ``lexical``, ``pos``, …), returns dimensions as
    ``[{name, value, definition, source}, …]`` plus ``vector`` and ``meta``.
    """
    # Pipeline path: compute_fingerprint(analyses_dict, book_id=...)
    if isinstance(analyses, Mapping) and _looks_like_analyses_bundle(analyses):
        return _fingerprint_from_analyses(analyses, book_id=book_id)

    # Legacy: analyses is sentences sequence, or kwargs carry analysis frames
    return analyze_fingerprint(analyses, book_id=book_id, **kwargs)


def _looks_like_analyses_bundle(obj: Mapping[str, Any]) -> bool:
    analysis_keys = {
        "mechanical",
        "lexical",
        "pos",
        "pos_syntax",
        "syntax",
        "sentiment",
        "emotion",
        "emotions",
        "dialogue",
        "pacing",
        "topics",
        "entities",
        "readability",
        "fingerprint",
    }
    if any(k in obj for k in analysis_keys):
        return True
    # JSON-loaded book profile style
    if "dimensions" in obj and "vector" in obj:
        return False
    return False


def _fingerprint_from_analyses(
    analyses: Mapping[str, Any],
    *,
    book_id: str | None,
) -> dict[str, Any]:
    """Inspectable fingerprint matching the public compute_fingerprint contract."""
    dimension_defs = {
        "sentence_length_mean": "Mean words per sentence.",
        "sentence_length_std": "Std. deviation of words per sentence.",
        "paragraph_length_mean": "Mean words per paragraph.",
        "lexical_ttr": "Type-token ratio.",
        "lexical_mtld": "MTLD lexical diversity.",
        "lexical_mattr": "Moving-average TTR.",
        "function_word_rate": "Function-word tokens / total tokens.",
        "punctuation_rate": "Punctuation characters per word.",
        "dialogue_ratio": "Dialogue words / total words.",
        "syntactic_depth_mean": "Mean dependency-tree depth.",
        "pronoun_rate": "Pronoun tokens / total tokens.",
        "pos_noun_density": "Noun+PROPN token proportion.",
        "pos_verb_density": "VERB token proportion.",
        "pos_adj_density": "ADJ token proportion.",
        "emotional_range": "Std of emotion intensity / entropy.",
        "topic_transition_rate": "Topic changes / sentences.",
        "pacing_mean": "Mean composite pacing score.",
        "structural_regularity": "1 - CV of sentence length.",
    }
    values: dict[str, float] = {}
    sources: dict[str, str] = {}

    def _set(name: str, value: Any, source: str) -> None:
        try:
            v = float(value)
        except (TypeError, ValueError):
            return
        if not np.isfinite(v):
            return
        values[name] = v
        sources[name] = source

    # Reuse legacy extractor by packing kwargs
    legacy = analyze_fingerprint(
        None,
        book_id=book_id,
        mechanical=analyses.get("mechanical"),
        lexical=analyses.get("lexical"),
        pos_syntax=analyses.get("pos_syntax") or analyses.get("pos") or analyses.get("syntax"),
        sentiment=analyses.get("sentiment"),
        emotion=analyses.get("emotions") or analyses.get("emotion"),
        dialogue=analyses.get("dialogue"),
        pacing=analyses.get("pacing"),
    )
    # Map legacy dim names → public names
    rename = {
        "mean_sentence_length": "sentence_length_mean",
        "sentence_length_cv": "sentence_length_std",  # converted to std below when mean known
        "mean_paragraph_length": "paragraph_length_mean",
        "lexical_ttr": "lexical_ttr",
        "lexical_mattr": "lexical_mattr",
        "function_word_rate": "function_word_rate",
        "punctuation_rate": "punctuation_rate",
        "dialogue_proportion": "dialogue_ratio",
        "syntax_depth_mean": "syntactic_depth_mean",
        "pronoun_rate": "pronoun_rate",
        "pos_noun_prop": "pos_noun_density",
        "pos_verb_prop": "pos_verb_density",
        "pos_adj_prop": "pos_adj_density",
        "emotion_range": "emotional_range",
        "pacing_mean": "pacing_mean",
    }
    dim_df = legacy.get("dimensions")
    cv_value: float | None = None
    if isinstance(dim_df, pd.DataFrame) and not dim_df.empty:
        for _, row in dim_df.iterrows():
            src_name = row.get("dimension")
            if src_name not in rename or not pd.notna(row.get("value")):
                continue
            if src_name == "sentence_length_cv":
                cv_value = float(row["value"])
                continue
            public = rename[src_name]
            _set(public, row["value"], str(row.get("source") or "legacy"))

    # Sentence-level mechanical length stats when book summary absent
    mech = analyses.get("mechanical")
    mech_sent = _sentence_frame(mech if isinstance(mech, (Mapping, pd.DataFrame)) else None)
    if not mech_sent.empty and "n_words" in mech_sent.columns:
        if "sentence_length_mean" not in values:
            _set("sentence_length_mean", float(mech_sent["n_words"].mean()), "mechanical.n_words")
        if "sentence_length_std" not in values:
            _set(
                "sentence_length_std",
                float(mech_sent["n_words"].std(ddof=0) or 0.0),
                "mechanical.n_words",
            )
        if "punctuation_rate" not in values and "n_punct" in mech_sent.columns:
            _set(
                "punctuation_rate",
                safe_divide(float(mech_sent["n_punct"].sum()), float(mech_sent["n_words"].sum())),
                "mechanical",
            )
        if "paragraph_length_mean" not in values and "paragraph_id" in mech_sent.columns:
            para = mech_sent.groupby("paragraph_id", dropna=False)["n_words"].sum()
            if len(para):
                _set("paragraph_length_mean", float(para.mean()), "mechanical.paragraph")

    if (
        "sentence_length_std" not in values
        and cv_value is not None
        and "sentence_length_mean" in values
    ):
        _set(
            "sentence_length_std",
            cv_value * values["sentence_length_mean"],
            sources.get("sentence_length_mean", "legacy"),
        )

    # MTLD from lexical diversity if present
    lex = analyses.get("lexical")
    if isinstance(lex, Mapping):
        div = lex.get("diversity")
        if isinstance(div, pd.DataFrame) and not div.empty and "mtld" in div.columns:
            _set("lexical_mtld", div.iloc[0]["mtld"], "lexical.diversity.mtld")
        elif isinstance(div, Mapping) and div.get("mtld") is not None:
            _set("lexical_mtld", div["mtld"], "lexical.diversity.mtld")
        elif isinstance(div, list) and div and isinstance(div[0], Mapping) and "mtld" in div[0]:
            _set("lexical_mtld", div[0]["mtld"], "lexical.diversity.mtld")

    # Topic transition rate
    topics = analyses.get("topics")
    topic_df = None
    if isinstance(topics, Mapping):
        asg = topics.get("assignments") or topics.get("sentence")
        if isinstance(asg, pd.DataFrame):
            topic_df = asg
        elif isinstance(asg, list):
            topic_df = pd.DataFrame(asg)
    elif isinstance(topics, pd.DataFrame):
        topic_df = topics
    if topic_df is not None and not topic_df.empty and "topic_id" in topic_df.columns:
        ids = topic_df["topic_id"].tolist()
        transitions = sum(1 for i in range(1, len(ids)) if ids[i] != ids[i - 1])
        _set(
            "topic_transition_rate",
            safe_divide(transitions, max(len(ids) - 1, 0)),
            "topics",
        )

    # Structural regularity from sentence length CV (idempotent if already set)
    if "sentence_length_mean" in values and "sentence_length_std" in values:
        cv = safe_divide(values["sentence_length_std"], values["sentence_length_mean"])
        _set("structural_regularity", 1.0 - min(cv, 1.0), "derived")

    dimensions = []
    for name, definition in dimension_defs.items():
        dimensions.append(
            {
                "name": name,
                "value": values.get(name),
                "definition": definition,
                "source": sources.get(name),
                "available": name in values,
                "kind": "measurement",
            }
        )
    vector_names = sorted(values.keys())
    vector_vals = [values[k] for k in vector_names]
    payload = {"dimensions": values, "docs_version": "fingerprint_v2"}
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:16]

    status = "ok" if vector_names else "empty"
    return {
        "dimensions": dimensions,
        "vector": {"names": vector_names, "values": vector_vals},
        "vector_frame": pd.DataFrame(
            [
                {
                    "dimension": n,
                    "value": values[n],
                    "definition": dimension_defs.get(n, ""),
                }
                for n in vector_names
            ]
        ),
        "profile": pd.DataFrame(
            [
                {
                    "book_id": book_id,
                    "n_dimensions_available": len(vector_names),
                    "n_dimensions_defined": len(dimension_defs),
                    "fingerprint_hash": digest,
                    "docs_version": "fingerprint_v2",
                    "kind": "measurement",
                    "note": "Fingerprint is a multidimensional profile, not a quality score.",
                }
            ]
        ),
        "dimension_docs": dimension_defs,
        "meta": {
            "kind": "measurement",
            "status": status,
            "book_id": book_id,
            "sources": sources,
            "fingerprint_hash": digest,
            "docs_version": "fingerprint_v2",
            "length_normalization": (
                "Rates are length-relative; raw means are reported as-is."
            ),
        },
    }


def _book_frame(result: Mapping[str, Any] | pd.DataFrame | None) -> pd.DataFrame:
    if result is None:
        return pd.DataFrame()
    if isinstance(result, pd.DataFrame):
        # Treat short frames as book summaries; long frames are sentence-level.
        return result if len(result) <= 5 else pd.DataFrame()
    if not isinstance(result, Mapping):
        return pd.DataFrame()
    for key in ("book", "book_summary"):
        if key in result and isinstance(result[key], pd.DataFrame):
            return result[key]
    return pd.DataFrame()


def _sentence_frame(result: Mapping[str, Any] | pd.DataFrame | None) -> pd.DataFrame:
    """Extract a sentence-level metrics frame from an analysis result."""
    if result is None:
        return pd.DataFrame()
    if isinstance(result, pd.DataFrame):
        return result if "n_words" in result.columns else pd.DataFrame()
    if not isinstance(result, Mapping):
        return pd.DataFrame()
    for key in ("sentence", "sentences"):
        val = result.get(key)
        if isinstance(val, pd.DataFrame) and not val.empty:
            return val
    return pd.DataFrame()


def _first_frame(result: Mapping[str, Any] | pd.DataFrame | None, key: str) -> pd.DataFrame:
    if result is None:
        return pd.DataFrame()
    if isinstance(result, pd.DataFrame):
        return result
    if not isinstance(result, Mapping):
        return pd.DataFrame()
    val = result.get(key)
    if isinstance(val, pd.DataFrame):
        return val
    return pd.DataFrame()
