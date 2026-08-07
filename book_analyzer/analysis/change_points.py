"""Multi-signal change-point detection.

Individual signal change points are reported separately from combined flags.

Policy for ``important`` labels
------------------------------
Combined / ``important`` flags require agreement from multiple signals — a single
noisy metric is never sufficient. Because high per-signal base rates make
accidental proximity agreement near-certain, ``important`` additionally requires:

1. At least ``min_signals_for_important`` distinct signals within ``proximity``
   sentences (default stricter than mere ``combined``).
2. A strength score (signal count × mean |local delta z|) above a relative
   threshold among combined events.
3. A density cap: at most roughly one ``important`` point per
   ``important_per_sentences`` sentences (top-K by strength). Excess candidates
   are demoted to ``combined``.

This module does not depend on ``ruptures``; detection uses sliding-mean
contrasts and thinned CUSUM with elevated thresholds.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from book_analyzer.analysis._common import normalize_units, zscore

logger = logging.getLogger(__name__)

# Default: ~1 important point per 300 sentences (sane literary density).
DEFAULT_IMPORTANT_PER_SENTENCES = 300
DEFAULT_Z_THRESHOLD = 2.75
DEFAULT_MIN_SIGNALS_IMPORTANT = 3
DEFAULT_PROXIMITY = 3


def analyze_change_points(
    sentences: Sequence[Any] | None = None,
    *,
    book_id: str | None = None,
    signals: Mapping[str, Sequence[float] | pd.Series | np.ndarray] | None = None,
    signal_frames: Mapping[str, pd.DataFrame | Mapping[str, Any]] | None = None,
    signal_columns: Mapping[str, str] | None = None,
    window: int = 15,
    z_threshold: float = DEFAULT_Z_THRESHOLD,
    min_signals_for_important: int = DEFAULT_MIN_SIGNALS_IMPORTANT,
    proximity: int = DEFAULT_PROXIMITY,
    important_per_sentences: int = DEFAULT_IMPORTANT_PER_SENTENCES,
    min_signals_for_combined: int = 2,
) -> dict[str, Any]:
    """Detect change points across one or more aligned signals.

    Parameters
    ----------
    signals :
        Optional mapping of signal_name -> array aligned to sentence order.
    signal_frames :
        Optional mapping of name -> sentence-level DataFrame (or analysis result
        dict with a ``sentence`` frame). Used with ``signal_columns``.
    signal_columns :
        Mapping of signal_name -> column name inside the corresponding frame.
    min_signals_for_important :
        Minimum distinct signals that must agree (within ``proximity``) for a
        combined change point to be *eligible* for ``important`` (before
        strength ranking and density cap).
    important_per_sentences :
        Density cap for ``important`` labels (~1 per this many sentences).
    """
    units = normalize_units(sentences or [])
    n = len(units)
    if n == 0 and not signals:
        return _empty(book_id)

    positions = [u.position if u.position is not None else (i / max(n - 1, 1)) for i, u in enumerate(units)]
    sentence_ids = [u.sentence_id for u in units] if units else [f"s{i:06d}" for i in range(n)]
    chapter_ids = [u.chapter_id for u in units] if units else [None] * n

    series_map: dict[str, np.ndarray] = {}
    if signals:
        for name, vals in signals.items():
            arr = np.asarray(list(vals), dtype=float)
            if arr.size == 0:
                continue
            series_map[name] = arr

    default_cols = {
        "sentiment": "compound",
        "emotion": "intensity",
        "syntax": "dep_tree_depth_mean",
        "dialogue": "dialogue_word_ratio",
        "pacing": "pacing_score",
        "sentence_length": "n_words",
    }
    cols = dict(default_cols)
    if signal_columns:
        cols.update(signal_columns)

    if signal_frames:
        for name, frame in signal_frames.items():
            df = _as_sent_df(frame)
            col = cols.get(name)
            if df.empty or not col or col not in df.columns:
                continue
            if units and "sentence_id" in df.columns:
                aligned = (
                    pd.DataFrame({"sentence_id": sentence_ids})
                    .merge(df[["sentence_id", col]].drop_duplicates("sentence_id"), how="left")
                )
                series_map[name] = aligned[col].fillna(0.0).astype(float).values
            else:
                series_map[name] = df[col].fillna(0.0).astype(float).values

    # Ensure lengths match
    if series_map:
        lengths = {k: len(v) for k, v in series_map.items()}
        target_n = n if n > 0 else max(lengths.values())
        for name, arr in list(series_map.items()):
            if len(arr) == 0:
                del series_map[name]
                continue
            if len(arr) != target_n:
                logger.warning(
                    "Signal %s length %s != %s; truncating/padding",
                    name,
                    len(arr),
                    target_n,
                )
                if len(arr) > target_n:
                    series_map[name] = arr[:target_n]
                else:
                    # Edge-pad (not zero-pad) to avoid fabricating a step change.
                    series_map[name] = np.pad(arr, (0, target_n - len(arr)), mode="edge")
            # Sanitize non-finite values after alignment.
            cleaned = np.asarray(series_map[name], dtype=float)
            if not np.isfinite(cleaned).all():
                fill = float(np.nanmean(cleaned)) if np.isfinite(cleaned).any() else 0.0
                cleaned = np.where(np.isfinite(cleaned), cleaned, fill)
            series_map[name] = cleaned
        n = target_n
        if len(sentence_ids) != n:
            sentence_ids = [f"s{i:06d}" for i in range(n)]
            positions = [i / max(n - 1, 1) for i in range(n)]
            chapter_ids = [None] * n

    if not series_map:
        return _empty(book_id, reason="No signals provided.")

    # With few signals, allow important at 2-way agreement; still density-capped.
    effective_min_important = min(
        min_signals_for_important,
        max(min_signals_for_combined, len(series_map)),
    )

    individual_rows: list[dict[str, Any]] = []
    cps_by_signal: dict[str, list[int]] = {}

    for name, arr in series_map.items():
        idxs = _sliding_mean_change_points(arr, window=window, z_threshold=z_threshold)
        cusum_idxs = _cusum_change_points(arr, z_threshold=z_threshold, min_gap=max(window, 8))
        merged = sorted(set(idxs) | set(cusum_idxs))
        cps_by_signal[name] = merged
        for idx in merged:
            individual_rows.append(
                {
                    "signal": name,
                    "index": int(idx),
                    "sentence_id": sentence_ids[idx],
                    "chapter_id": chapter_ids[idx],
                    "position": float(positions[idx]),
                    "value": float(arr[idx]),
                    "importance": "individual",
                    "kind": "measurement",
                }
            )

    individual_df = pd.DataFrame(individual_rows)

    max_important = max(1, n // max(important_per_sentences, 1))
    combined_df = _combine_change_points(
        cps_by_signal,
        sentence_ids=sentence_ids,
        chapter_ids=chapter_ids,
        positions=positions,
        proximity=proximity,
        min_signals_for_important=effective_min_important,
        min_signals_for_combined=min_signals_for_combined,
        series_map=series_map,
        max_important=max_important,
    )

    anomalous_chapters = _anomalous_chapters(
        series_map, chapter_ids, sentence_ids, positions
    )

    n_important = (
        int((combined_df["importance"] == "important").sum())
        if not combined_df.empty and "importance" in combined_df.columns
        else 0
    )

    return {
        "individual": individual_df,
        "combined": combined_df,
        "anomalous_chapters": anomalous_chapters,
        "signals_used": list(series_map.keys()),
        "meta": {
            "kind": "measurement",
            "status": "ok",
            "book_id": book_id,
            "window": window,
            "z_threshold": z_threshold,
            "min_signals_for_important": effective_min_important,
            "min_signals_for_combined": min_signals_for_combined,
            "proximity": proximity,
            "important_per_sentences": important_per_sentences,
            "max_important": max_important,
            "n_important": n_important,
            "n_sentences": n,
            "policy": (
                "Combined events need multi-signal proximity agreement. "
                f"'important' requires >={effective_min_important} signals, "
                "competitive strength vs peers, and a density cap of ~1 per "
                f"{important_per_sentences} sentences (top-K by strength). "
                "Most combined detections remain labeled 'combined', not 'important'. "
                "A single noisy metric alone is never 'important'."
            ),
        },
    }


def compute_change_points(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return analyze_change_points(*args, **kwargs)


def _as_sent_df(obj: Any) -> pd.DataFrame:
    if obj is None:
        return pd.DataFrame()
    if isinstance(obj, pd.DataFrame):
        return obj
    if isinstance(obj, Mapping):
        if "sentence" in obj and isinstance(obj["sentence"], pd.DataFrame):
            return obj["sentence"]
    return pd.DataFrame()


def _sliding_mean_change_points(
    arr: np.ndarray,
    *,
    window: int,
    z_threshold: float,
) -> list[int]:
    n = len(arr)
    w = max(3, int(window))
    if n < w * 2:
        return []
    arr = np.asarray(arr, dtype=float)
    if not np.isfinite(arr).any():
        return []
    diffs = []
    centers = []
    for i in range(w, n - w):
        left = arr[i - w : i]
        right = arr[i : i + w]
        diffs.append(float(np.nanmean(right) - np.nanmean(left)))
        centers.append(i)
    if not diffs or not any(np.isfinite(diffs)):
        return []
    zs = zscore(diffs)
    hits = [centers[i] for i, z in enumerate(zs) if np.isfinite(z) and abs(z) >= z_threshold]
    # Thin adjacent hits within half-window
    return _thin_indices(hits, min_gap=max(w // 2, 3))


def _cusum_change_points(
    arr: np.ndarray,
    *,
    z_threshold: float = 2.75,
    min_gap: int = 8,
) -> list[int]:
    """Two-sided CUSUM on z-scored series with elevated threshold and thinning."""
    if len(arr) < 10:
        return []
    z = zscore(arr.tolist())
    s_pos = 0.0
    s_neg = 0.0
    idxs = []
    # Stronger than sliding-mean so CUSUM is not a flood source.
    threshold = z_threshold * 2.5
    for i, val in enumerate(z):
        s_pos = max(0.0, s_pos + val)
        s_neg = min(0.0, s_neg + val)
        if s_pos > threshold or s_neg < -threshold:
            idxs.append(i)
            s_pos = 0.0
            s_neg = 0.0
    return _thin_indices(idxs, min_gap=min_gap)


def _thin_indices(idxs: Sequence[int], *, min_gap: int) -> list[int]:
    thinned: list[int] = []
    for idx in sorted(idxs):
        if not thinned or idx - thinned[-1] >= min_gap:
            thinned.append(int(idx))
    return thinned


def _local_delta_z(arr: np.ndarray, center: int, half: int = 5) -> float:
    """Absolute mean-shift around center, in series z units."""
    if len(arr) < 2:
        return 0.0
    center = int(np.clip(center, 0, len(arr) - 1))
    left = arr[max(0, center - half) : center]
    right = arr[center : min(len(arr), center + half)]
    if left.size == 0 or right.size == 0:
        return 0.0
    sd = float(np.nanstd(arr))
    if not np.isfinite(sd) or sd < 1e-12:
        sd = 1.0
    delta = abs(float(np.nanmean(right) - np.nanmean(left)))
    if not np.isfinite(delta):
        return 0.0
    return delta / sd


def _combine_change_points(
    cps_by_signal: dict[str, list[int]],
    *,
    sentence_ids: list[str | None],
    chapter_ids: list[Any],
    positions: list[float],
    proximity: int,
    min_signals_for_important: int,
    min_signals_for_combined: int,
    series_map: dict[str, np.ndarray],
    max_important: int,
) -> pd.DataFrame:
    # Collect all indices with contributing signals
    events: list[dict[str, Any]] = []
    all_idxs = sorted({i for idxs in cps_by_signal.values() for i in idxs})
    used = set()

    for idx in all_idxs:
        if idx in used:
            continue
        # Cluster nearby indices
        cluster = [idx]
        for j in all_idxs:
            if j != idx and abs(j - idx) <= proximity:
                cluster.append(j)
        cluster = sorted(set(cluster))
        for c in cluster:
            used.add(c)

        contributors: dict[str, list[int]] = defaultdict(list)
        for name, idxs in cps_by_signal.items():
            for i in idxs:
                if any(abs(i - c) <= proximity for c in cluster):
                    contributors[name].append(i)

        center = int(np.median(cluster))
        n_signals = len(contributors)
        deltas = {
            name: _local_delta_z(series_map[name], center)
            for name in contributors
            if name in series_map and len(series_map[name]) > 0
        }
        mean_delta = float(np.mean(list(deltas.values()))) if deltas else 0.0
        strength = float(n_signals) * mean_delta

        if n_signals >= min_signals_for_important:
            importance = "important_candidate"
        elif n_signals >= min_signals_for_combined:
            importance = "combined"
        else:
            importance = "single_signal_only"

        events.append(
            {
                "index": center,
                "sentence_id": sentence_ids[center],
                "chapter_id": chapter_ids[center],
                "position": float(positions[center]),
                "n_signals": n_signals,
                "signals": sorted(contributors.keys()),
                "signal_indices": {k: v for k, v in contributors.items()},
                "importance": importance,
                "strength": strength,
                "explanation": (
                    f"Change flagged by {n_signals} signal(s): "
                    + ", ".join(sorted(contributors.keys()))
                    + "."
                ),
                "component_deltas": {
                    name: float(
                        series_map[name][min(center + 3, len(series_map[name]) - 1)]
                        - series_map[name][max(center - 3, 0)]
                    )
                    for name in contributors
                    if name in series_map and len(series_map[name]) > 0
                },
                "kind": "measurement",
            }
        )

    # Promote only top-K candidates by strength; demote the rest to combined.
    candidates = [e for e in events if e["importance"] == "important_candidate"]
    candidates.sort(key=lambda e: e["strength"], reverse=True)
    # Relative strength gate: require at least median strength among candidates
    # when many candidates exist (avoids labeling weak multi-signal noise).
    if len(candidates) >= 4:
        strengths = [e["strength"] for e in candidates]
        floor = float(np.median(strengths))
        candidates = [e for e in candidates if e["strength"] >= floor]
    keep = {id(e) for e in candidates[:max_important]}

    for e in events:
        if e["importance"] == "important_candidate":
            if id(e) in keep:
                e["importance"] = "important"
                e["explanation"] += (
                    f" Labeled important (strength={e['strength']:.3f}; "
                    f"density-capped top {max_important})."
                )
            else:
                e["importance"] = "combined"
                e["explanation"] += (
                    " Multi-signal agreement present but not labeled important "
                    "(below strength rank / density cap)."
                )
        elif e["importance"] == "combined":
            e["explanation"] += " Not labeled important (insufficient signal agreement)."
        elif e["importance"] == "single_signal_only":
            e["explanation"] += " Not labeled important (insufficient signal agreement)."

    return pd.DataFrame(events)


def _anomalous_chapters(
    series_map: dict[str, np.ndarray],
    chapter_ids: list[Any],
    sentence_ids: list[Any],
    positions: list[float],
) -> pd.DataFrame:
    if not chapter_ids or all(c is None for c in chapter_ids):
        return pd.DataFrame()
    df = pd.DataFrame({"chapter_id": chapter_ids})
    for name, arr in series_map.items():
        df[name] = arr
    rows = []
    for chap, g in df.groupby("chapter_id", dropna=False):
        scores = {}
        for name in series_map:
            # Chapter mean vs global
            global_mean = float(df[name].mean())
            global_std = float(df[name].std(ddof=0)) or 1.0
            scores[name] = abs(float(g[name].mean()) - global_mean) / global_std
        mean_z = float(np.mean(list(scores.values())))
        agreeing = [k for k, v in scores.items() if v >= 1.25]
        rows.append(
            {
                "chapter_id": chap,
                "anomaly_score": mean_z,
                "signals_elevated": agreeing,
                "n_signals_elevated": len(agreeing),
                "importance": (
                    "important"
                    if len(agreeing) >= 2
                    else ("notable" if len(agreeing) == 1 else "none")
                ),
                "explanation": (
                    f"Chapter mean deviation driven by: {', '.join(agreeing)}"
                    if agreeing
                    else "No strong multi-signal deviation."
                ),
                "per_signal_z": scores,
                "kind": "measurement",
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values("anomaly_score", ascending=False).reset_index(drop=True)


def _empty(book_id: str | None, reason: str | None = None) -> dict[str, Any]:
    return {
        "individual": pd.DataFrame(),
        "combined": pd.DataFrame(),
        "anomalous_chapters": pd.DataFrame(),
        "signals_used": [],
        "meta": {
            "kind": "measurement",
            "status": "empty" if not reason else "unavailable",
            "book_id": book_id,
            "reason": reason,
        },
    }
