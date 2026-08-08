"""Structural rhythm from recurring changes in measurable signals.

Uses cautious language: patterns are described as consistent with measured
structure, not as intentional authorial design unless evidence warrants it.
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

CAUTION = (
    "Detected patterns are consistent with the measured signals; "
    "they are not claims of intentional structural design."
)


def analyze_rhythm(
    sentences: Sequence[Any] | None = None,
    *,
    book_id: str | None = None,
    dialogue: pd.DataFrame | Mapping[str, Any] | None = None,
    sentiment: pd.DataFrame | Mapping[str, Any] | None = None,
    emotion: pd.DataFrame | Mapping[str, Any] | None = None,
    syntax: pd.DataFrame | Mapping[str, Any] | None = None,
    pacing: pd.DataFrame | Mapping[str, Any] | None = None,
    window: int = 21,
    min_cycle_lag: int = 5,
    max_cycle_lag: int = 80,
) -> dict[str, Any]:
    """Detect structural rhythm patterns from multi-signal trajectories."""
    units = normalize_units(sentences or [])
    if not units:
        return _empty(book_id)

    base = pd.DataFrame(
        [
            {
                "sentence_id": u.sentence_id,
                "paragraph_id": u.paragraph_id,
                "chapter_id": u.chapter_id,
                "position": u.position,
                "sentence_length": len(tokenize_words(u.text or "")),
            }
            for u in units
        ]
    ).sort_values("position").reset_index(drop=True)

    # Paragraph length series
    if base["paragraph_id"].notna().any():
        base["paragraph_length"] = base.groupby("paragraph_id")["sentence_length"].transform("sum")
    else:
        base["paragraph_length"] = base["sentence_length"]

    signals: dict[str, np.ndarray] = {
        "sentence_length": base["sentence_length"].astype(float).values,
        "paragraph_length": base["paragraph_length"].astype(float).values,
    }

    missing_signals: list[str] = []
    for name, src, col in [
        ("dialogue", dialogue, "dialogue_word_ratio"),
        ("sentiment", sentiment, "compound"),
        ("emotion", emotion, "intensity"),
        ("syntax", syntax, "dep_tree_depth_mean"),
        ("pacing", pacing, "pacing_score"),
    ]:
        df = _as_df(src)
        if not df.empty and col in df.columns and "sentence_id" in df.columns:
            merged = base.merge(
                df[["sentence_id", col]].drop_duplicates("sentence_id"),
                on="sentence_id",
                how="left",
            )
            signals[name] = merged[col].fillna(0.0).astype(float).values
            base[name] = signals[name]
        else:
            signals[name] = np.zeros(len(base))
            base[name] = 0.0
            missing_signals.append(name)

    # Smooth signals for trajectory display; cycle detection uses raw (see below).
    smoothed = {
        k: rolling_mean(v.tolist(), window=window) for k, v in signals.items()
    }
    # A missing auxiliary is zero-filled above (so the trajectory/chapter-shape
    # columns still exist for inspection), but a constant-zero placeholder is
    # not a real signal — counting it in n_signals or averaging its (zero)
    # volatility into global_volatility_mean would understate how volatile the
    # book's actually-measured signals are.
    available_signal_names = [k for k in smoothed if k not in missing_signals]

    cycles = _detect_cycles(
        signals,
        smooth_window=window,
        min_lag=min_cycle_lag,
        max_lag=max_cycle_lag,
    )
    buildup_release = _buildup_release(smoothed.get("pacing", smoothed["sentence_length"]), base)
    dense_sparse = _alternating_dense_sparse(smoothed["sentence_length"], base)
    irregular = _irregular_sections(smoothed, base)
    chapter_shapes = _chapter_shapes(base, list(smoothed.keys()))
    symmetry = _rough_symmetry(smoothed)

    profile = pd.DataFrame(
        [
            {
                "book_id": book_id,
                "n_signals": len(available_signal_names),
                "n_cycle_candidates": int(len(cycles)),
                "n_buildup_release": int(len(buildup_release)),
                "n_dense_sparse_alternations": int(len(dense_sparse)),
                "n_irregular_sections": int(len(irregular)),
                "symmetry_score": symmetry.get("score"),
                "global_volatility_mean": (
                    float(np.mean([volatility(smoothed[k].tolist()) for k in available_signal_names]))
                    if available_signal_names
                    else 0.0
                ),
                "missing_signals": missing_signals,
                "kind": "measurement",
                "caution": CAUTION,
            }
        ]
    )

    return {
        "trajectory": base.assign(
            **{f"{k}_smoothed": v for k, v in smoothed.items()},
            kind="measurement",
        ),
        "cycles": cycles,
        "buildup_release": buildup_release,
        "dense_sparse_alternation": dense_sparse,
        "irregular_sections": irregular,
        "chapter_shapes": chapter_shapes,
        "symmetry": pd.DataFrame([symmetry]),
        "profile": profile,
        "meta": {
            "kind": "measurement",
            "status": "partial" if missing_signals else "ok",
            "book_id": book_id,
            "window": window,
            "missing_signals": missing_signals,
            "caution": CAUTION,
            "interpretation_note": CAUTION,
        },
    }


def compute_rhythm(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return analyze_rhythm(*args, **kwargs)


def _as_df(obj: Any) -> pd.DataFrame:
    if obj is None:
        return pd.DataFrame()
    if isinstance(obj, pd.DataFrame):
        return obj
    if isinstance(obj, Mapping):
        if "sentence" in obj:
            sent = obj["sentence"]
            return sent if isinstance(sent, pd.DataFrame) else pd.DataFrame()
        # Column-oriented mapping (must include sentence_id for a usable merge).
        if "sentence_id" in obj:
            try:
                return pd.DataFrame(obj)
            except ValueError:
                return pd.DataFrame()
    return pd.DataFrame()


def _detect_cycles(
    signals: dict[str, np.ndarray],
    *,
    smooth_window: int,
    min_lag: int,
    max_lag: int,
    min_autocorr: float = 0.28,
) -> pd.DataFrame:
    """Autocorrelation peak lags as cycle candidates (measurement).

    Computed on mean-centered *raw* signals (not the display smoother) so the
    smoothing window cannot imprint a fake period. Lags must exceed the
    smoothing window; significance threshold is elevated above weak noise.
    """
    rows = []
    # Ignore lags that could reflect the smoother's inherent correlation length.
    effective_min_lag = max(int(min_lag), int(smooth_window) + 1)
    for name, series in signals.items():
        arr = np.asarray(series, dtype=float)
        if arr.size < max(effective_min_lag * 2, 20):
            continue
        # Detrend with a long moving mean so residual autocorr is not DC drift.
        trend = rolling_mean(arr.tolist(), window=max(smooth_window * 3, 31))
        arr = arr - trend
        arr = arr - np.mean(arr)
        denom = float(np.dot(arr, arr)) or 1.0
        max_lag_eff = min(max_lag, arr.size // 2)
        if effective_min_lag > max_lag_eff:
            continue
        best_lag = None
        best_corr = -1.0
        for lag in range(effective_min_lag, max_lag_eff + 1):
            corr = float(np.dot(arr[:-lag], arr[lag:]) / denom)
            if corr > best_corr:
                best_corr = corr
                best_lag = lag
        if best_lag is not None and best_corr >= min_autocorr:
            rows.append(
                {
                    "signal": name,
                    "cycle_lag_sentences": int(best_lag),
                    "autocorr": float(best_corr),
                    "confidence": _corr_confidence(best_corr),
                    "kind": "measurement",
                    "caution": CAUTION,
                    "note": (
                        "Autocorrelation peak on detrended raw signal is consistent "
                        f"with a recurring ~{best_lag}-sentence rhythm in '{name}' "
                        f"(lag > smooth_window={smooth_window})."
                    ),
                }
            )
    return pd.DataFrame(rows)


def _corr_confidence(corr: float) -> str:
    if corr >= 0.5:
        return "moderate"
    if corr >= 0.35:
        return "low"
    return "very_low"


def _buildup_release(series: np.ndarray, base: pd.DataFrame) -> pd.DataFrame:
    """Find rise-then-fall segments suggestive of buildup/release."""
    arr = np.asarray(series, dtype=float)
    if arr.size < 10:
        return pd.DataFrame()
    zs = zscore(arr.tolist())
    rows = []
    i = 1
    while i < len(zs) - 1:
        # Look for local peak with rising before and falling after
        if zs[i] >= zs[i - 1] and zs[i] >= zs[i + 1] and zs[i] > 0.8:
            # Walk back for start of rise
            left = i
            while left > 0 and zs[left - 1] <= zs[left]:
                left -= 1
            right = i
            while right < len(zs) - 1 and zs[right + 1] <= zs[right]:
                right += 1
            if i - left >= 3 and right - i >= 3:
                rows.append(
                    {
                        "start_index": left,
                        "peak_index": i,
                        "end_index": right,
                        "start_position": float(base.iloc[left]["position"]),
                        "peak_position": float(base.iloc[i]["position"]),
                        "end_position": float(base.iloc[right]["position"]),
                        "peak_z": float(zs[i]),
                        "pattern": "buildup_release_candidate",
                        "kind": "measurement",
                        "caution": CAUTION,
                    }
                )
                i = right + 1
                continue
        i += 1
    return pd.DataFrame(rows)


def _alternating_dense_sparse(length_series: np.ndarray, base: pd.DataFrame) -> pd.DataFrame:
    zs = zscore(np.asarray(length_series, dtype=float).tolist())
    labels = ["dense" if z > 0.5 else ("sparse" if z < -0.5 else "mid") for z in zs]
    rows = []
    i = 0
    segments = []
    while i < len(labels):
        j = i + 1
        while j < len(labels) and labels[j] == labels[i]:
            j += 1
        if labels[i] != "mid" and j - i >= 3:
            segments.append((labels[i], i, j - 1))
        i = j
    for k in range(1, len(segments)):
        a, b = segments[k - 1], segments[k]
        if a[0] != b[0] and {a[0], b[0]} == {"dense", "sparse"}:
            rows.append(
                {
                    "first_type": a[0],
                    "second_type": b[0],
                    "first_start": a[1],
                    "first_end": a[2],
                    "second_start": b[1],
                    "second_end": b[2],
                    "start_position": float(base.iloc[a[1]]["position"]),
                    "end_position": float(base.iloc[b[2]]["position"]),
                    "pattern": "dense_sparse_alternation",
                    "kind": "measurement",
                    "caution": CAUTION,
                }
            )
    return pd.DataFrame(rows)


def _irregular_sections(
    smoothed: dict[str, np.ndarray],
    base: pd.DataFrame,
    win: int = 15,
) -> pd.DataFrame:
    """Sections where multi-signal volatility is unusually high."""
    n = len(base)
    if n < win * 2:
        return pd.DataFrame()
    vol_series = np.zeros(n)
    for series in smoothed.values():
        arr = np.asarray(series, dtype=float)
        local = np.array(
            [
                float(np.std(arr[max(0, i - win) : min(n, i + win + 1)]))
                for i in range(n)
            ]
        )
        vol_series += zscore(local.tolist())
    vol_series /= max(len(smoothed), 1)
    rows = []
    thresh = 1.25
    i = 0
    while i < n:
        if vol_series[i] < thresh:
            i += 1
            continue
        j = i + 1
        while j < n and vol_series[j] >= thresh:
            j += 1
        if j - i >= 4:
            rows.append(
                {
                    "start_index": i,
                    "end_index": j - 1,
                    "start_position": float(base.iloc[i]["position"]),
                    "end_position": float(base.iloc[j - 1]["position"]),
                    "mean_irregularity_z": float(np.mean(vol_series[i:j])),
                    "pattern": "irregular_section",
                    "kind": "measurement",
                    "caution": CAUTION,
                }
            )
        i = j
    return pd.DataFrame(rows)


def _chapter_shapes(base: pd.DataFrame, signal_names: list[str]) -> pd.DataFrame:
    if "chapter_id" not in base.columns or base.empty:
        return pd.DataFrame()
    rows = []
    for chap, g in base.groupby("chapter_id", dropna=False):
        g = g.sort_values("position")
        shape = {}
        for name in signal_names:
            if name not in g.columns:
                continue
            vals = g[name].astype(float).values
            if vals.size == 0:
                continue
            # Simple shape signature: start/mid/end means
            thirds = np.array_split(vals, 3)
            fallback = float(np.mean(vals)) if vals.size else 0.0

            def _third_mean(part: np.ndarray, *, default: float = fallback) -> float:
                return float(np.mean(part)) if part.size else default

            shape[name] = {
                "start": _third_mean(thirds[0]) if len(thirds) > 0 else 0.0,
                "mid": _third_mean(thirds[1]) if len(thirds) > 1 else _third_mean(thirds[0]),
                "end": _third_mean(thirds[2]) if len(thirds) > 2 else _third_mean(thirds[-1]),
            }
        rows.append(
            {
                "chapter_id": chap,
                "n_sentences": int(len(g)),
                "shape": shape,
                "kind": "measurement",
                "caution": CAUTION,
            }
        )
    return pd.DataFrame(rows)


def _rough_symmetry(smoothed: dict[str, np.ndarray]) -> dict[str, Any]:
    scores = []
    for _name, series in smoothed.items():
        arr = np.asarray(series, dtype=float)
        if arr.size < 10:
            continue
        if float(np.nanstd(arr)) <= 1e-9:
            scores.append(0.0)
            continue
        rev = arr[::-1]
        corr = float(np.corrcoef(arr, rev)[0, 1])
        scores.append(corr if np.isfinite(corr) else 0.0)
    score = float(np.mean(scores)) if scores else 0.0
    return {
        "score": score,
        "confidence": "low" if abs(score) < 0.4 else "moderate",
        "kind": "measurement",
        "caution": CAUTION,
        "note": (
            "Symmetry score correlates each signal with its time-reversal; "
            "high values are consistent with mirrored trajectories."
        ),
    }


def _empty(book_id: str | None) -> dict[str, Any]:
    return {
        "trajectory": pd.DataFrame(),
        "cycles": pd.DataFrame(),
        "buildup_release": pd.DataFrame(),
        "dense_sparse_alternation": pd.DataFrame(),
        "irregular_sections": pd.DataFrame(),
        "chapter_shapes": pd.DataFrame(),
        "symmetry": pd.DataFrame(),
        "profile": pd.DataFrame(),
        "meta": {"kind": "measurement", "status": "empty", "book_id": book_id, "caution": CAUTION},
    }
