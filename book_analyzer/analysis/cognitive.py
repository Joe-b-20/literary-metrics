"""Cognitive-texture PROFILE from measurable proxies.

This is a descriptive profile of textual texture (density, variety, nesting,
emotional variability, recurrence). It is NOT a claim about intelligence,
difficulty for all readers, or author cognition.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from book_analyzer.analysis._common import entropy, safe_divide

logger = logging.getLogger(__name__)

LIMITATIONS = (
    "Cognitive-texture scores are proxies derived from surface linguistic "
    "measurements. They do not measure intelligence, cognitive ability, "
    "authorial skill, or guaranteed reader difficulty. Component availability "
    "depends on upstream analyses. Missing components are omitted and weights "
    "are renormalized."
)

DEFAULT_WEIGHTS: dict[str, float] = {
    "syntactic_depth": 0.12,
    "lexical_diversity": 0.12,
    "semantic_change_rate": 0.10,
    "entity_density": 0.08,
    "topic_mixture": 0.08,
    "sentence_variability": 0.10,
    "emotional_entropy": 0.10,
    "recurrence": 0.08,
    "pronoun_density": 0.08,
    "clause_density": 0.14,
}

FORMULA = (
    "Each available component is squashed to [0,1] via x_norm = x / (x + scale) "
    "for non-negative scalars (or passed through if already in [0,1]). "
    "For recurrence, the raw score is inverted so high recurrence lowers "
    "cognitive-texture variety: recurrence_component = 1 - recurrence_raw. "
    "composite = sum(weight_i * component_i) / sum(weights of available components)."
)

SCALAR_SCALES: dict[str, float] = {
    "syntactic_depth": 4.0,
    "lexical_diversity": 0.8,
    "semantic_change_rate": 1.0,
    "entity_density": 50.0,
    "topic_mixture": 3.0,
    "sentence_variability": 1.0,
    "emotional_entropy": 2.5,
    "recurrence": 1.0,
    "pronoun_density": 0.2,
    "clause_density": 0.5,
}

COMPONENT_DEFS: dict[str, str] = {
    "syntactic_depth": "Mean dependency-tree depth (nesting proxy).",
    "lexical_diversity": "MATTR/TTR/MTLD lexical diversity.",
    "semantic_change_rate": "Mean adjacent embedding cosine distance when embeddings present.",
    "entity_density": "Named entities per 1k words.",
    "topic_mixture": "Entropy of topic-share distribution.",
    "sentence_variability": "Coefficient of variation of sentence length.",
    "emotional_entropy": "Mean per-sentence emotion entropy (or book-level entropy).",
    "recurrence": "Inverse of lexical/motif recurrence (high recurrence → lower texture variety).",
    "pronoun_density": "Pronoun token proportion.",
    "clause_density": "Mean clause density from syntactic parse.",
}


def compute_cognitive_texture(
    analyses: Mapping[str, Any] | None = None,
    *,
    book_id: str | None = None,
    weights: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Compute a cognitive-texture profile from available analysis artifacts."""
    analyses = dict(analyses or {})
    w = dict(DEFAULT_WEIGHTS)
    if weights:
        for k, v in weights.items():
            if k in w:
                w[k] = float(v)

    raw: dict[str, float | None] = {k: None for k in DEFAULT_WEIGHTS}
    sources: dict[str, str] = {}

    pos = analyses.get("pos")
    if pos is None:
        pos = analyses.get("pos_syntax")
    if pos is None:
        pos = analyses.get("syntax")
    pos_book = _bookish(pos)
    if not pos_book.empty:
        row = pos_book.iloc[0]
        if "dep_tree_depth_mean" in row and pd.notna(row["dep_tree_depth_mean"]):
            raw["syntactic_depth"] = float(row["dep_tree_depth_mean"])
            sources["syntactic_depth"] = "pos_syntax.book"
        if "clause_density_mean" in row and pd.notna(row["clause_density_mean"]):
            raw["clause_density"] = float(row["clause_density_mean"])
            sources["clause_density"] = "pos_syntax.book"
        if "pos_PRON_prop" in row and pd.notna(row["pos_PRON_prop"]):
            raw["pronoun_density"] = float(row["pos_PRON_prop"])
            sources["pronoun_density"] = "pos_syntax.book"

    lex = analyses.get("lexical")
    lex_div = _nested(lex, "diversity")
    if not lex_div.empty:
        row = lex_div.iloc[0]
        for col in ("mattr", "mtld", "ttr"):
            if col in row and pd.notna(row[col]):
                val = float(row[col])
                if col == "mtld":
                    val = val / (val + 50.0)
                raw["lexical_diversity"] = val
                sources["lexical_diversity"] = f"lexical.diversity.{col}"
                break

    mech = _frame(analyses.get("mechanical"))
    if not mech.empty and "n_words" in mech.columns:
        lengths = mech["n_words"].astype(float)
        raw["sentence_variability"] = safe_divide(
            float(lengths.std(ddof=0) or 0.0), float(lengths.mean() or 1.0)
        )
        sources["sentence_variability"] = "mechanical.n_words"
    else:
        fp_dims = _fingerprint_dims(analyses.get("fingerprint"))
        # analyze_fingerprint's dimension names are "mean_sentence_length" and
        # "sentence_length_cv" (already std/mean), not "sentence_length_mean" /
        # "sentence_length_std" — those belong to the unrelated compute_fingerprint
        # variant and never appear in the pipeline's fingerprint.json.
        if "sentence_length_cv" in fp_dims:
            raw["sentence_variability"] = fp_dims["sentence_length_cv"]
            sources["sentence_variability"] = "fingerprint"

    emo_src = analyses.get("emotions")
    if emo_src is None:
        emo_src = analyses.get("emotion")
    emo_book = _bookish(emo_src, keys=("book_summary", "book"))
    if not emo_book.empty and "entropy_mean" in emo_book.columns and pd.notna(
        emo_book.iloc[0]["entropy_mean"]
    ):
        raw["emotional_entropy"] = float(emo_book.iloc[0]["entropy_mean"])
        sources["emotional_entropy"] = "emotion.book_summary"
    else:
        emo = _frame(emo_src)
        if not emo.empty and "emotion_entropy" in emo.columns:
            raw["emotional_entropy"] = float(emo["emotion_entropy"].mean())
            sources["emotional_entropy"] = "emotion.sentence"

    ent_book = _bookish(analyses.get("entities"))
    if not ent_book.empty:
        row = ent_book.iloc[0]
        if "entities_per_1k_words" in row and pd.notna(row["entities_per_1k_words"]):
            raw["entity_density"] = float(row["entities_per_1k_words"])
            sources["entity_density"] = "entities.book"

    topic_mix = _topic_mixture(analyses.get("topics"))
    if topic_mix is not None:
        raw["topic_mixture"] = topic_mix
        sources["topic_mixture"] = "topics"

    sem = _semantic_change(analyses)
    if sem is not None:
        raw["semantic_change_rate"] = sem
        sources["semantic_change_rate"] = "embeddings"

    rec = _recurrence_score(analyses)
    if rec is not None:
        raw["recurrence"] = rec
        sources["recurrence"] = "motifs_or_lexical"

    # Direct scalar overrides / lightweight sentence proxies
    if isinstance(analyses.get("semantic_change_rate"), (int, float)) and np.isfinite(
        float(analyses["semantic_change_rate"])
    ):
        raw["semantic_change_rate"] = float(analyses["semantic_change_rate"])
        sources["semantic_change_rate"] = "semantic_change_rate_arg"
    if isinstance(analyses.get("recurrence_score"), (int, float)) and np.isfinite(
        float(analyses["recurrence_score"])
    ):
        raw["recurrence"] = float(analyses["recurrence_score"])
        sources["recurrence"] = "recurrence_score_arg"
    if isinstance(analyses.get("topic_mixture"), (int, float)) and np.isfinite(
        float(analyses["topic_mixture"])
    ):
        raw["topic_mixture"] = float(analyses["topic_mixture"])
        sources["topic_mixture"] = "topic_mixture_arg"
    sent_proxy = analyses.get("sentence")
    if isinstance(sent_proxy, Mapping) and raw["sentence_variability"] is None:
        if isinstance(sent_proxy.get("variability"), (int, float)):
            raw["sentence_variability"] = float(sent_proxy["variability"])
            sources["sentence_variability"] = "sentences"

    if raw["pronoun_density"] is None:
        fp_dims = _fingerprint_dims(analyses.get("fingerprint"))
        if "pronoun_rate" in fp_dims:
            raw["pronoun_density"] = fp_dims["pronoun_rate"]
            sources["pronoun_density"] = "fingerprint"

    components: dict[str, float | None] = {k: None for k in DEFAULT_WEIGHTS}
    available_weights: dict[str, float] = {}
    for name, value in raw.items():
        if value is None or not np.isfinite(value):
            continue
        if name == "recurrence":
            clipped = min(max(float(value), 0.0), 1.0)
            components[name] = float(1.0 - clipped)
        else:
            scale = SCALAR_SCALES.get(name, 1.0)
            v = float(value)
            if 0.0 <= v <= 1.0 and name in {
                "lexical_diversity",
                "pronoun_density",
                "sentence_variability",
            }:
                components[name] = v
            else:
                components[name] = float(v / (v + scale)) if v >= 0 else 0.0
        available_weights[name] = w[name]

    weight_sum = sum(available_weights.values()) or 1.0
    composite = (
        sum(components[k] * available_weights[k] for k in available_weights) / weight_sum
        if available_weights
        else None
    )

    components_df = pd.DataFrame(
        [
            {
                "component": name,
                "definition": COMPONENT_DEFS.get(name, ""),
                "raw_value": raw[name],
                "normalized_value": components[name],
                "weight_default": w[name],
                "weight_used": available_weights.get(name),
                "available": name in available_weights,
                "source": sources.get(name),
                "scale": SCALAR_SCALES.get(name),
                "kind": "measurement",
            }
            for name in DEFAULT_WEIGHTS
        ]
    )

    if not available_weights:
        status = "empty"
    elif len(available_weights) < len(DEFAULT_WEIGHTS):
        status = "partial"
    else:
        status = "ok"

    profile = pd.DataFrame(
        [
            {
                "book_id": book_id,
                "cognitive_texture_composite": float(composite) if composite is not None else None,
                "n_components_available": int(len(available_weights)),
                "n_components_defined": int(len(DEFAULT_WEIGHTS)),
                "formula": FORMULA,
                "limitations": LIMITATIONS,
                "kind": "measurement",
                "interpretation_note": (
                    "Descriptive texture profile only — not a measure of intelligence."
                ),
            }
        ]
    )

    return {
        "components": components_df,
        "weights": {k: available_weights.get(k) for k in w},
        "weights_default": dict(w),
        "formula": FORMULA,
        "limitations": LIMITATIONS,
        "composite": float(composite) if composite is not None else None,
        "profile": profile,
        "meta": {
            "kind": "measurement",
            "status": status,
            "book_id": book_id,
            "limitations": LIMITATIONS,
            "sources": sources,
            "formula": FORMULA,
        },
    }


def analyze_cognitive(
    sentences_or_analyses: Any = None,
    *,
    book_id: str | None = None,
    weights: Mapping[str, float] | None = None,
    lexical: Mapping[str, Any] | None = None,
    pos_syntax: Mapping[str, Any] | None = None,
    emotion: Mapping[str, Any] | None = None,
    entities: Mapping[str, Any] | None = None,
    fingerprint: Mapping[str, Any] | None = None,
    mechanical: Mapping[str, Any] | None = None,
    semantic_change_rate: float | None = None,
    recurrence_score: float | None = None,
    topic_mixture: float | None = None,
    analyses: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Compute cognitive-texture profile.

    Accepts either an ``analyses`` mapping of upstream results, or individual
    keyword artifacts (``lexical``, ``pos_syntax``, …), optionally with
    structured ``sentences`` for lightweight proxies.
    """
    from book_analyzer.analysis._common import normalize_units, tokenize_words

    bundled: dict[str, Any] = dict(analyses or {})
    # First positional may be analyses mapping or sentence units
    if isinstance(sentences_or_analyses, Mapping) and any(
        k in sentences_or_analyses
        for k in ("lexical", "pos_syntax", "pos", "emotion", "entities", "fingerprint")
    ):
        bundled.update(sentences_or_analyses)
        units: list[Any] = []
    else:
        units = normalize_units(sentences_or_analyses) if sentences_or_analyses else []

    if lexical is not None:
        bundled["lexical"] = lexical
    if pos_syntax is not None:
        bundled["pos_syntax"] = pos_syntax
    if emotion is not None:
        bundled["emotion"] = emotion
    if entities is not None:
        bundled["entities"] = entities
    if fingerprint is not None:
        bundled["fingerprint"] = fingerprint
    if mechanical is not None:
        bundled["mechanical"] = mechanical
    if semantic_change_rate is not None:
        bundled["semantic_change_rate"] = semantic_change_rate
    if recurrence_score is not None:
        bundled["recurrence_score"] = recurrence_score
    if topic_mixture is not None:
        bundled["topic_mixture"] = topic_mixture
    bundled.update({k: v for k, v in kwargs.items() if v is not None})

    # Lightweight sentence proxies when not already present
    if units:
        lengths = [len(tokenize_words(u.text or "")) for u in units]
        if "sentence_variability" not in bundled and lengths:
            cv = safe_divide(float(np.std(lengths)), float(np.mean(lengths) or 1))
            bundled.setdefault("sentence", {"variability": cv, "lengths": lengths})

    return compute_cognitive_texture(bundled, book_id=book_id, weights=weights)


def compute_cognitive(*args: Any, **kwargs: Any) -> dict[str, Any]:
    if args and not isinstance(args[0], Mapping):
        return analyze_cognitive(*args, **kwargs)
    if args and isinstance(args[0], Mapping):
        return compute_cognitive_texture(args[0], **kwargs)
    return analyze_cognitive(**kwargs)


def _frame(obj: Any) -> pd.DataFrame:
    if obj is None:
        return pd.DataFrame()
    if isinstance(obj, pd.DataFrame):
        return obj
    if isinstance(obj, Mapping):
        for k in ("sentence", "entities", "data"):
            if isinstance(obj.get(k), pd.DataFrame):
                return obj[k]
            if isinstance(obj.get(k), list):
                return pd.DataFrame(obj[k])
    if isinstance(obj, list):
        return pd.DataFrame(obj)
    return pd.DataFrame()


def _nested(obj: Any, key: str) -> pd.DataFrame:
    if isinstance(obj, Mapping):
        val = obj.get(key)
        if isinstance(val, pd.DataFrame):
            return val
        if isinstance(val, list):
            return pd.DataFrame(val)
        if isinstance(val, Mapping):
            return pd.DataFrame([val])
    return pd.DataFrame()


def _bookish(obj: Any, keys: Sequence[str] = ("book", "book_summary")) -> pd.DataFrame:
    if obj is None:
        return pd.DataFrame()
    if isinstance(obj, Mapping):
        for k in keys:
            val = obj.get(k)
            if isinstance(val, pd.DataFrame) and not val.empty:
                return val
            if isinstance(val, list) and val:
                return pd.DataFrame(val)
            if isinstance(val, Mapping):
                return pd.DataFrame([val])
    if isinstance(obj, pd.DataFrame) and len(obj) <= 5:
        return obj
    return pd.DataFrame()


def _fingerprint_dims(fp: Any) -> dict[str, float]:
    """Flatten a fingerprint payload's dimensions/vector into ``{name: value}``.

    The pipeline's ``analyze_fingerprint`` (fingerprint.py) stores each
    dimension's name under the key ``"dimension"`` (matching the DataFrame
    column name), not ``"name"``. ``fp["vector"]`` may be a JSON-serialized
    DataFrame (list of ``{"dimension": ..., "value": ...}`` records) rather
    than the ``{"names": [...], "values": [...]}`` shape used elsewhere.
    """
    out: dict[str, float] = {}
    if not isinstance(fp, Mapping):
        return out

    def _record_value(d: Any) -> tuple[str, float] | None:
        if not isinstance(d, Mapping):
            return None
        name = d.get("dimension", d.get("name"))
        value = d.get("value")
        if name is None or value is None:
            return None
        try:
            return str(name), float(value)
        except (TypeError, ValueError):
            return None

    dims = fp.get("dimensions")
    if isinstance(dims, list):
        for d in dims:
            rec = _record_value(d)
            if rec is not None:
                out[rec[0]] = rec[1]
    elif isinstance(dims, pd.DataFrame) and "dimension" in dims.columns and "value" in dims.columns:
        for _, row in dims.iterrows():
            if pd.notna(row["value"]):
                out[str(row["dimension"])] = float(row["value"])

    vec = fp.get("vector")
    if isinstance(vec, Mapping) and "names" in vec and "values" in vec:
        for n, v in zip(vec["names"], vec["values"]):
            try:
                out[str(n)] = float(v)
            except (TypeError, ValueError):
                continue
    elif isinstance(vec, list):
        for d in vec:
            rec = _record_value(d)
            if rec is not None:
                out[rec[0]] = rec[1]
    elif isinstance(vec, pd.DataFrame) and "dimension" in vec.columns and "value" in vec.columns:
        for _, row in vec.iterrows():
            if pd.notna(row["value"]):
                out[str(row["dimension"])] = float(row["value"])
    return out


def _topic_mixture(topics: Any) -> float | None:
    if topics is None:
        return None
    if isinstance(topics, Mapping):
        # `or` on two candidates is unsafe once either side may be a real
        # (non-empty) DataFrame — pandas raises on `DataFrame.__bool__`
        # instead of picking the first truthy value, so this must stay an
        # explicit None-check chain (this crashed every time a real
        # prevalence/assignments frame was actually passed in).
        prev = topics.get("prevalence_by_chapter")
        if prev is None:
            prev = topics.get("prevalence")
        if isinstance(prev, pd.DataFrame) and not prev.empty:
            if "topic_id" in prev.columns and "share" in prev.columns:
                real = prev[prev["topic_id"].astype(int) >= 0]
                if real.empty or real["share"].isna().all():
                    return None
                shares = real.groupby("topic_id")["share"].mean().values
                return float(entropy(shares))
            share_cols = [c for c in prev.columns if c.startswith("topic_") or c == "share"]
            if share_cols:
                vals = prev[share_cols].astype(float).mean().values
                return float(entropy(vals))
        assigns = topics.get("assignments")
        if assigns is None:
            assigns = topics.get("sentence")
        df = (
            assigns
            if isinstance(assigns, pd.DataFrame)
            else (pd.DataFrame(assigns) if isinstance(assigns, list) else pd.DataFrame())
        )
        if not df.empty and "topic_id" in df.columns:
            real = df[df["topic_id"].astype(int) >= 0]
            if real.empty:
                return None
            counts = real["topic_id"].value_counts(normalize=True).values
            return float(entropy(counts))
    return None


def _semantic_change(analyses: Mapping[str, Any]) -> float | None:
    for key in ("embeddings_meta", "embeddings", "semantic_drift"):
        obj = analyses.get(key)
        if isinstance(obj, Mapping):
            for k in (
                "mean_adjacent_distance",
                "semantic_change_rate",
                "drift_mean",
                "mean_step_distance",
                "cumulative_drift",
            ):
                if k in obj and obj[k] is not None:
                    try:
                        val = float(obj[k])
                        if np.isfinite(val):
                            # cumulative_drift grows with length; prefer mean when both present
                            if k == "cumulative_drift" and "mean_step_distance" in obj:
                                continue
                            return val
                    except (TypeError, ValueError):
                        pass
            meta = obj.get("meta") if isinstance(obj.get("meta"), Mapping) else {}
            for k in ("mean_adjacent_distance", "semantic_change_rate", "mean_step_distance"):
                if k in meta:
                    try:
                        val = float(meta[k])
                        if np.isfinite(val):
                            return val
                    except (TypeError, ValueError):
                        pass
    return None


def _recurrence_score(analyses: Mapping[str, Any]) -> float | None:
    motifs = analyses.get("motifs")
    if isinstance(motifs, Mapping):
        m = motifs.get("motifs")
        if isinstance(m, pd.DataFrame) and not m.empty and "n_occurrences" in m.columns:
            mean_occ = float(m["n_occurrences"].mean())
            return float(min(mean_occ / 10.0, 1.0))
        if isinstance(m, list) and m:
            occs = [float(x.get("n_occurrences", 0)) for x in m if isinstance(x, Mapping)]
            if occs:
                return float(min(float(np.mean(occs)) / 10.0, 1.0))
    lex = analyses.get("lexical")
    lex_div = _nested(lex, "diversity")
    if not lex_div.empty and "hapax_ratio" in lex_div.columns and pd.notna(
        lex_div.iloc[0]["hapax_ratio"]
    ):
        return float(1.0 - min(max(float(lex_div.iloc[0]["hapax_ratio"]), 0.0), 1.0))
    return None
