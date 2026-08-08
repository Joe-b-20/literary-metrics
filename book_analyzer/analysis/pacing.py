"""Transparent composite pacing profile from observable components.

Every composite score exposes its components and formula. This is a measurement
construct, not a claim about intentional narrative pacing.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from book_analyzer.analysis._common import (
    normalize_units,
    rolling_mean,
    tokenize_words,
    volatility,
    zscore,
)

logger = logging.getLogger(__name__)

# Default weights for the composite (sum to 1.0). Documented and overridable.
DEFAULT_WEIGHTS: dict[str, float] = {
    "short_sentence_signal": 0.18,  # shorter sentences → higher pacing
    "short_paragraph_signal": 0.10,
    "dialogue_density": 0.18,
    "punctuation_intensity": 0.12,
    "low_syntax_complexity": 0.12,  # simpler syntax → higher pacing (optional)
    "scene_break_signal": 0.08,
    "sentiment_volatility": 0.11,
    "emotion_volatility": 0.11,
}

PACING_FORMULA = (
    "pacing_raw = sum_i(weight_i * component_i_z_or_01); "
    "pacing_score = sigmoid(pacing_raw) mapped to [0,1] via "
    "(pacing_raw - min)/(max-min) within-book min-max after z-weighted sum. "
    "Each component is first z-scored within the book (or already 0-1). "
    "short_* signals use inverted length z-scores so shorter => higher pacing."
)


def analyze_pacing(
    sentences: Sequence[Any] | None = None,
    *,
    book_id: str | None = None,
    dialogue: pd.DataFrame | Mapping[str, Any] | None = None,
    syntax: pd.DataFrame | Mapping[str, Any] | None = None,
    sentiment: pd.DataFrame | Mapping[str, Any] | None = None,
    emotion: pd.DataFrame | Mapping[str, Any] | None = None,
    mechanical: pd.DataFrame | Mapping[str, Any] | None = None,
    weights: Mapping[str, float] | None = None,
    smooth_window: int = 11,
    paragraph_lengths: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Build a transparent pacing profile.

    Optional auxiliary DataFrames (sentence-level) supply dialogue density,
    syntactic complexity, sentiment/emotion for volatility components.
    Missing auxiliaries are zero-filled and noted in meta.
    """
    units = normalize_units(sentences or [])
    if not units:
        return _empty(book_id)

    w = dict(DEFAULT_WEIGHTS)
    if weights:
        w.update({k: float(v) for k, v in weights.items() if k in w})
    # Renormalize weights
    s = sum(w.values()) or 1.0
    w = {k: v / s for k, v in w.items()}

    base = pd.DataFrame(
        [
            {
                "sentence_id": u.sentence_id,
                "paragraph_id": u.paragraph_id,
                "chapter_id": u.chapter_id,
                "position": u.position,
                "n_words": len(tokenize_words(u.text or "")),
                "n_chars": len(u.text or ""),
                "n_punct": sum(1 for ch in (u.text or "") if not ch.isalnum() and not ch.isspace()),
                "is_scene_break": _is_scene_break(u.text or ""),
            }
            for u in units
        ]
    ).sort_values("position").reset_index(drop=True)

    dlg_df = _as_sent_df(dialogue)
    syn_df = _as_sent_df(syntax)
    sent_df = _as_sent_df(sentiment)
    emo_df = _as_sent_df(emotion)
    mech_df = _as_sent_df(mechanical)

    missing: list[str] = []

    # Dialogue density
    if not dlg_df.empty and "dialogue_word_ratio" in dlg_df.columns:
        base = _merge_col(base, dlg_df, "dialogue_word_ratio", "dialogue_density")
    else:
        base["dialogue_density"] = 0.0
        missing.append("dialogue")

    # Syntax complexity (use dep depth / clause density if present)
    if not syn_df.empty:
        if "dep_tree_depth_mean" in syn_df.columns:
            base = _merge_col(base, syn_df, "dep_tree_depth_mean", "syntax_complexity")
        elif "clause_density" in syn_df.columns:
            base = _merge_col(base, syn_df, "clause_density", "syntax_complexity")
        else:
            base["syntax_complexity"] = 0.0
            missing.append("syntax_complexity_column")
    else:
        base["syntax_complexity"] = 0.0
        missing.append("syntax")

    # Sentiment compound for local volatility
    if not sent_df.empty and "compound" in sent_df.columns:
        base = _merge_col(base, sent_df, "compound", "sentiment_compound")
    else:
        base["sentiment_compound"] = 0.0
        missing.append("sentiment")

    # Emotion intensity
    if not emo_df.empty and "intensity" in emo_df.columns:
        base = _merge_col(base, emo_df, "intensity", "emotion_intensity")
    else:
        base["emotion_intensity"] = 0.0
        missing.append("emotion")

    # Prefer mechanical scene-break labels when available; keep local heuristic as fallback.
    if not mech_df.empty and "is_scene_break" in mech_df.columns:
        base = _merge_col(base, mech_df, "is_scene_break", "mech_scene_break")
        base["is_scene_break"] = (
            base["is_scene_break"].astype(bool) | base["mech_scene_break"].astype(bool)
        )
        base = base.drop(columns=["mech_scene_break"])
    else:
        missing.append("mechanical")

    # Paragraph length signal
    if paragraph_lengths:
        base["paragraph_n_words"] = base["paragraph_id"].map(
            lambda p: float(paragraph_lengths.get(p, np.nan)) if p is not None else np.nan
        )
    else:
        # Estimate from sentence aggregation
        if "paragraph_id" in base and base["paragraph_id"].notna().any():
            para_sum = base.groupby("paragraph_id")["n_words"].transform("sum")
            base["paragraph_n_words"] = para_sum
        else:
            base["paragraph_n_words"] = base["n_words"]

    # Component construction
    base["short_sentence_signal"] = -zscore(base["n_words"].tolist())
    base["short_paragraph_signal"] = -zscore(base["paragraph_n_words"].fillna(base["n_words"]).tolist())
    base["dialogue_density_z"] = zscore(base["dialogue_density"].tolist())
    base["punctuation_intensity"] = zscore(
        (base["n_punct"] / base["n_words"].clip(lower=1)).tolist()
    )
    base["low_syntax_complexity"] = -zscore(base["syntax_complexity"].tolist())
    base["scene_break_signal"] = base["is_scene_break"].astype(float)

    # Local volatility via absolute diff of rolling series
    sent_smooth = rolling_mean(base["sentiment_compound"].fillna(0).tolist(), window=5)
    emo_smooth = rolling_mean(base["emotion_intensity"].fillna(0).tolist(), window=5)
    base["sentiment_volatility"] = _local_abs_diff(sent_smooth)
    base["emotion_volatility"] = _local_abs_diff(emo_smooth)
    base["sentiment_volatility_z"] = zscore(base["sentiment_volatility"].tolist())
    base["emotion_volatility_z"] = zscore(base["emotion_volatility"].tolist())

    # Map components used in formula
    components = {
        "short_sentence_signal": base["short_sentence_signal"].values,
        "short_paragraph_signal": base["short_paragraph_signal"].values,
        "dialogue_density": base["dialogue_density_z"].values,
        "punctuation_intensity": base["punctuation_intensity"].values,
        "low_syntax_complexity": base["low_syntax_complexity"].values,
        "scene_break_signal": zscore(base["scene_break_signal"].tolist()),
        "sentiment_volatility": base["sentiment_volatility_z"].values,
        "emotion_volatility": base["emotion_volatility_z"].values,
    }

    # Missing auxiliaries are zero-filled above so every component column still
    # exists for inspection, but a constant zero series should not silently
    # dilute the composite at its full declared weight. Exclude components
    # backed by a missing input and renormalize the remaining weights over
    # only the components actually available (mirrors cognitive.py's
    # available-weight renormalization).
    component_missing_source = {
        "dialogue_density": "dialogue",
        "low_syntax_complexity": "syntax",
        "sentiment_volatility": "sentiment",
        "emotion_volatility": "emotion",
    }
    unavailable_components = {
        name
        for name, source in component_missing_source.items()
        if source in missing or f"{source}_column" in missing
    }
    available_weights = {k: v for k, v in w.items() if k not in unavailable_components}
    available_weight_sum = sum(available_weights.values()) or 1.0

    raw = np.zeros(len(base), dtype=float)
    for name, weight in available_weights.items():
        raw += (weight / available_weight_sum) * np.asarray(components[name], dtype=float)

    # Within-book min-max to [0,1]
    rmin, rmax = float(np.min(raw)), float(np.max(raw))
    if abs(rmax - rmin) < 1e-12:
        score = np.full_like(raw, 0.5)
    else:
        score = (raw - rmin) / (rmax - rmin)

    base["pacing_raw"] = raw
    base["pacing_score"] = score
    base["pacing_smoothed"] = rolling_mean(score.tolist(), window=smooth_window)
    smoothed = base["pacing_smoothed"].to_numpy(dtype=float)
    if smoothed.size < 2:
        base["pacing_acceleration"] = 0.0
    else:
        base["pacing_acceleration"] = np.gradient(smoothed)

    # Store individual components for inspectability
    for name, vals in components.items():
        base[f"component__{name}"] = vals
        base[f"weight__{name}"] = w[name]

    base["kind"] = "measurement"

    # Acceleration / slowdown regions
    regions = _acceleration_regions(base)
    chapter = _chapter_summary(base)
    book = pd.DataFrame(
        [
            {
                "book_id": book_id,
                "pacing_mean": float(base["pacing_score"].mean()),
                "pacing_std": float(base["pacing_score"].std(ddof=0)),
                "pacing_volatility": volatility(base["pacing_score"].tolist()),
                "high_pacing_frac": float((base["pacing_score"] >= 0.7).mean()),
                "low_pacing_frac": float((base["pacing_score"] <= 0.3).mean()),
                "kind": "measurement",
                "formula": PACING_FORMULA,
                "weights": w,
                "weights_used": available_weights,
            }
        ]
    )

    return {
        "sentence": base,
        "chapter": chapter,
        "book": book,
        "regions": regions,
        "weights": w,
        "weights_used": available_weights,
        "formula": PACING_FORMULA,
        "meta": {
            "kind": "measurement",
            # Honest status: any zero-filled/missing auxiliary means the
            # composite is not built from the full declared component set.
            "status": "partial" if missing else "ok",
            "book_id": book_id,
            "missing_inputs": missing,
            "interpretation_note": (
                "Pacing score is a transparent composite of surface features; "
                "it is not a claim about intentional narrative tempo."
            ),
        },
    }


def compute_pacing(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return analyze_pacing(*args, **kwargs)


def _as_sent_df(obj: Any) -> pd.DataFrame:
    if obj is None:
        return pd.DataFrame()
    if isinstance(obj, pd.DataFrame):
        return obj
    if isinstance(obj, Mapping):
        if "sentence" in obj and isinstance(obj["sentence"], pd.DataFrame):
            return obj["sentence"]
        return pd.DataFrame(obj)
    return pd.DataFrame()


def _merge_col(
    base: pd.DataFrame,
    other: pd.DataFrame,
    src_col: str,
    dest_col: str,
) -> pd.DataFrame:
    cols = ["sentence_id", src_col]
    if "sentence_id" not in other.columns or src_col not in other.columns:
        base[dest_col] = 0.0
        return base
    right = other[cols].drop_duplicates("sentence_id").rename(columns={src_col: dest_col})
    # Avoid colliding with an existing column of the same name in base.
    if dest_col in base.columns and dest_col != src_col:
        base = base.drop(columns=[dest_col])
    elif src_col in base.columns and src_col == dest_col:
        # Overwrite via temp name then assign.
        tmp = f"__tmp_{dest_col}"
        right = right.rename(columns={dest_col: tmp})
        merged = base.drop(columns=[src_col], errors="ignore").merge(
            right, on="sentence_id", how="left"
        )
        merged[dest_col] = merged[tmp].fillna(0.0)
        return merged.drop(columns=[tmp])
    merged = base.merge(right, on="sentence_id", how="left")
    merged[dest_col] = merged[dest_col].fillna(0.0)
    return merged


def _local_abs_diff(values: np.ndarray | list[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return arr
    d = np.abs(np.diff(arr, prepend=arr[0]))
    return d


def _is_scene_break(text: str) -> bool:
    t = text.strip()
    if not t:
        return False
    if len(t) <= 8 and all(ch in "*-–—.#•·_ " for ch in t):
        return True
    return False


def _acceleration_regions(df: pd.DataFrame, z_thresh: float = 1.0) -> pd.DataFrame:
    acc = df["pacing_acceleration"].values
    zs = zscore(acc.tolist())
    rows = []
    for i, z in enumerate(zs):
        if abs(z) < z_thresh:
            continue
        rows.append(
            {
                "sentence_id": df.iloc[i]["sentence_id"],
                "position": df.iloc[i]["position"],
                "chapter_id": df.iloc[i].get("chapter_id"),
                "pacing_score": float(df.iloc[i]["pacing_score"]),
                "acceleration": float(acc[i]),
                "acceleration_z": float(z),
                "region_type": "acceleration" if z > 0 else "slowdown",
                "kind": "measurement",
            }
        )
    # Sustained high/low
    score = df["pacing_score"].tolist()
    for label, pred in (("high_density", lambda x: x >= 0.7), ("low_density", lambda x: x <= 0.3)):
        i = 0
        while i < len(score):
            if not pred(score[i]):
                i += 1
                continue
            j = i + 1
            while j < len(score) and pred(score[j]):
                j += 1
            if j - i >= 4:
                rows.append(
                    {
                        "sentence_id": df.iloc[i]["sentence_id"],
                        "position": df.iloc[i]["position"],
                        "chapter_id": df.iloc[i].get("chapter_id"),
                        "pacing_score": float(np.mean(score[i:j])),
                        "acceleration": float(np.mean(acc[i:j])),
                        "acceleration_z": np.nan,
                        "region_type": label,
                        "start_index": i,
                        "end_index": j - 1,
                        "kind": "measurement",
                    }
                )
            i = j
    return pd.DataFrame(rows)


def _chapter_summary(df: pd.DataFrame) -> pd.DataFrame:
    if "chapter_id" not in df.columns:
        return pd.DataFrame()
    g = df.groupby("chapter_id", dropna=False)
    out = g.agg(
        pacing_mean=("pacing_score", "mean"),
        pacing_std=("pacing_score", "std"),
        pacing_min=("pacing_score", "min"),
        pacing_max=("pacing_score", "max"),
        acceleration_mean=("pacing_acceleration", "mean"),
        dialogue_density_mean=("dialogue_density", "mean"),
        n_sentences=("sentence_id", "count"),
        position=("position", "mean"),
    ).reset_index()
    out["kind"] = "measurement"
    return out


def _empty(book_id: str | None) -> dict[str, Any]:
    return {
        "sentence": pd.DataFrame(),
        "chapter": pd.DataFrame(),
        "book": pd.DataFrame(),
        "regions": pd.DataFrame(),
        "weights": DEFAULT_WEIGHTS,
        "formula": PACING_FORMULA,
        "meta": {"kind": "measurement", "status": "empty", "book_id": book_id},
    }
