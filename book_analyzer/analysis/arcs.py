"""Position-normalized narrative arcs (0–1) with optional shape matching.

Produces sentiment / emotion / pacing / syntax / dialogue arcs, a change-point
map, and optional arc-shape similarity (rise-fall, fall-rise, flat, steady-rise,
steady-fall) with alternatives and confidence. Never forces a shape assignment.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from book_analyzer.analysis._common import rolling_mean, volatility, zscore

logger = logging.getLogger(__name__)

# Template shapes on a fixed grid (approx. [-1, 1])
ARC_TEMPLATES: dict[str, np.ndarray] = {
    "rise-fall": np.concatenate([np.linspace(-1, 1, 25), np.linspace(1, -1, 25)]),
    "fall-rise": np.concatenate([np.linspace(1, -1, 25), np.linspace(-1, 1, 25)]),
    "flat": np.zeros(50),
    "steady-rise": np.linspace(-1, 1, 50),
    "steady-fall": np.linspace(1, -1, 50),
    # Aliases kept for callers that use underscore names
    "rise_fall": np.concatenate([np.linspace(-1, 1, 25), np.linspace(1, -1, 25)]),
    "fall_rise": np.concatenate([np.linspace(1, -1, 25), np.linspace(-1, 1, 25)]),
    "steady_rise": np.linspace(-1, 1, 50),
    "steady_fall": np.linspace(1, -1, 50),
}

PRIMARY_TEMPLATES = ("rise-fall", "fall-rise", "flat", "steady-rise", "steady-fall")


def analyze_arcs(
    sentences: Sequence[Any] | Mapping[str, Sequence[float]] | None = None,
    *,
    trajectories: Mapping[str, Sequence[float]] | None = None,
    book_id: str | None = None,
    positions: Sequence[float] | None = None,
    sentiment: pd.DataFrame | Mapping[str, Any] | None = None,
    emotion: pd.DataFrame | Mapping[str, Any] | None = None,
    pacing: pd.DataFrame | Mapping[str, Any] | None = None,
    syntax: pd.DataFrame | Mapping[str, Any] | None = None,
    dialogue: pd.DataFrame | Mapping[str, Any] | None = None,
    change_points: pd.DataFrame | Mapping[str, Any] | None = None,
    n_bins: int = 50,
    smooth_window: int = 11,
    match_shapes: bool = True,
    min_shape_confidence: float = 0.35,
) -> dict[str, Any]:
    """Build 0–1 position-normalized arcs from text units and/or trajectories.

    Parameters
    ----------
    sentences :
        Structured text units, **or** (legacy) a mapping of signal name -> values
        when ``trajectories`` is omitted.
    trajectories :
        Mapping of signal name -> sequence of float values (sentence-aligned).
        Typical keys: ``sentiment``, ``emotion``, ``pacing``, ``syntax``, ``dialogue``.
    positions :
        Optional positions aligned to each trajectory. When omitted, uses unit
        positions or evenly spaced [0, 1] values.
    """
    # Allow first positional arg to be either units or a trajectory map
    if isinstance(sentences, Mapping) and trajectories is None and not any(
        hasattr(v, "get") and "text" in (v if isinstance(v, Mapping) else {})
        for v in list(sentences.values())[:1]
    ):
        # Heuristic: mapping of name->sequence rather than list of units
        sample_val = next(iter(sentences.values()), None) if sentences else None
        if sample_val is not None and not isinstance(sample_val, (str, bytes, Mapping)):
            try:
                list(sample_val)  # type: ignore[arg-type]
                trajectories = sentences  # type: ignore[assignment]
                sentences = None
            except TypeError:
                pass

    traj_map = {k: list(v) for k, v in (trajectories or {}).items() if v is not None}
    derived_positions: list[float] | None = None
    sentence_ids: list[str | None] | None = None

    if not traj_map:
        from book_analyzer.analysis._common import normalize_units

        units = normalize_units(sentences or [])  # type: ignore[arg-type]
        if units:
            derived_positions = [
                float(u.position) if u.position is not None else float(i) / max(len(units) - 1, 1)
                for i, u in enumerate(units)
            ]
            sentence_ids = [u.sentence_id for u in units]
            traj_map = _trajectories_from_frames(
                units,
                sentiment=sentiment,
                emotion=emotion,
                pacing=pacing,
                syntax=syntax,
                dialogue=dialogue,
            )
            if positions is None:
                positions = derived_positions

    if not traj_map:
        return _empty(book_id)

    lengths = [len(v) for v in traj_map.values()]
    n = max(lengths) if lengths else 0
    if n == 0:
        return _empty(book_id)

    n_bins = max(1, int(n_bins))
    smooth_window = max(1, int(smooth_window))

    # Align lengths (truncate/pad with NaN)
    for name, vals in list(traj_map.items()):
        arr = np.asarray(vals, dtype=float)
        if len(arr) < n:
            padded = np.full(n, np.nan)
            padded[: len(arr)] = arr
            traj_map[name] = padded.tolist()
        elif len(arr) > n:
            traj_map[name] = arr[:n].tolist()
            logger.warning("Trajectory %s truncated from %s to %s", name, len(arr), n)

    if positions is not None and len(positions) > 0:
        pos = np.asarray(list(positions)[:n], dtype=float)
        if len(pos) < n:
            # Extend evenly after last known position
            if len(pos) == 1:
                pos = np.linspace(float(pos[0]), 1.0, n)
            else:
                extra = np.linspace(float(pos[-1]), 1.0, n - len(pos) + 1)[1:]
                pos = np.concatenate([pos, extra])
    else:
        pos = np.linspace(0.0, 1.0, n) if n > 1 else np.asarray([0.0])

    pos_norm = _normalize_positions(pos)

    rows: list[dict[str, Any]] = []
    for i in range(n):
        row: dict[str, Any] = {
            "index": i,
            "position": float(pos[i]),
            "position_norm": float(pos_norm[i]),
            "kind": "measurement",
        }
        for name, vals in traj_map.items():
            try:
                row[name] = float(vals[i]) if vals[i] == vals[i] else np.nan  # NaN-safe
            except Exception as exc:  # noqa: BLE001
                logger.warning("Bad value in trajectory %s[%s]: %s", name, i, exc)
                row[name] = np.nan
        rows.append(row)

    trajectory = pd.DataFrame(rows)

    if sentence_ids is not None and len(sentence_ids) == len(trajectory):
        trajectory["sentence_id"] = sentence_ids

    # Smoothed companions
    for name in traj_map:
        try:
            raw = trajectory[name].astype(float)
            filled = raw.fillna(float(raw.mean()) if raw.notna().any() else 0.0)
            trajectory[f"{name}_smoothed"] = rolling_mean(filled.tolist(), window=smooth_window)
            trajectory[f"{name}_z"] = zscore(filled.tolist())
        except Exception as exc:  # noqa: BLE001
            logger.warning("Smoothing failed for arc %s: %s", name, exc)

    # Binned arcs
    binned = _bin_arcs(trajectory, list(traj_map.keys()), n_bins=n_bins)

    # Shape matching
    shape_rows: list[dict[str, Any]] = []
    if match_shapes:
        for name in traj_map:
            series = (
                binned[binned["arc"] == name]["value"].astype(float).fillna(0.0).values
                if not binned.empty
                else trajectory[name].astype(float).fillna(0.0).values
            )
            matches = _match_shapes(np.asarray(series, dtype=float))
            if not matches:
                continue
            best = matches[0]
            assigned = best["template"] if best["similarity"] >= min_shape_confidence else None
            shape_rows.append(
                {
                    "arc": name,
                    "assigned_shape": assigned,
                    "best_similarity": float(best["similarity"]),
                    "confidence": _sim_confidence(float(best["similarity"])),
                    "alternatives": matches[:5],
                    "method": "pearson_corr_vs_templates",
                    "forced": False,
                    "kind": "measurement",
                    "note": (
                        "Shape assignment kept only when similarity exceeds "
                        f"{min_shape_confidence}; otherwise assigned_shape is null."
                    ),
                }
            )
    shapes = pd.DataFrame(shape_rows)

    # Intrinsic change-point map (z-score of first difference)
    cp_rows: list[dict[str, Any]] = []
    for name in traj_map:
        vals = trajectory[name].astype(float).fillna(0.0).values
        if len(vals) < 4:
            continue
        diffs = np.diff(vals)
        z = zscore(diffs.tolist())
        for i, zv in enumerate(z):
            if abs(zv) >= 2.0:
                cp_rows.append(
                    {
                        "arc": name,
                        "index": i + 1,
                        "position_norm": float(pos_norm[i + 1]),
                        "z_score": float(zv),
                        "value": float(vals[i + 1]),
                        "kind": "measurement",
                    }
                )
    change_point_map = pd.DataFrame(cp_rows)
    if change_points is not None:
        external = _external_change_points(change_points, pos_norm)
        if not external.empty:
            change_point_map = (
                pd.concat([change_point_map, external], ignore_index=True)
                if not change_point_map.empty
                else external
            )

    summary = pd.DataFrame(
        [
            {
                "book_id": book_id,
                "n_points": int(n),
                "arcs_available": list(traj_map.keys()),
                "n_bins": n_bins,
                "volatility": {k: volatility(trajectory[k].dropna().tolist()) for k in traj_map},
                "kind": "measurement",
            }
        ]
    )

    return {
        "trajectory": trajectory,
        "binned": binned,
        "shapes": shapes,
        "change_point_map": change_point_map,
        "arcs": {k: trajectory[k].tolist() for k in traj_map},
        "positions": pos_norm.tolist(),
        "summary": summary,
        "templates": {k: ARC_TEMPLATES[k].tolist() for k in PRIMARY_TEMPLATES},
        "meta": {
            "kind": "measurement",
            "status": "ok",
            "book_id": book_id,
            "n_bins": n_bins,
            "min_shape_confidence": min_shape_confidence,
            "interpretation_note": (
                "Arc shapes are similarity matches to simple templates, not "
                "authoritative narrative categories."
            ),
        },
    }


def compute_arcs(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return analyze_arcs(*args, **kwargs)


def _as_sent(obj: Any) -> pd.DataFrame:
    if obj is None:
        return pd.DataFrame()
    if isinstance(obj, pd.DataFrame):
        return obj
    if isinstance(obj, Mapping):
        if "sentence" in obj and isinstance(obj["sentence"], pd.DataFrame):
            return obj["sentence"]
        if "trajectory" in obj and isinstance(obj["trajectory"], pd.DataFrame):
            return obj["trajectory"]
    return pd.DataFrame()


def _trajectories_from_frames(
    units: Sequence[Any],
    *,
    sentiment: Any,
    emotion: Any,
    pacing: Any,
    syntax: Any,
    dialogue: Any,
) -> dict[str, list[float]]:
    base = pd.DataFrame({"sentence_id": [u.sentence_id for u in units]})
    specs = [
        ("sentiment", sentiment, "compound"),
        ("emotion", emotion, "intensity"),
        ("emotion_entropy", emotion, "emotion_entropy"),
        ("pacing", pacing, "pacing_score"),
        ("syntax", syntax, "dep_tree_depth_mean"),
        ("dialogue", dialogue, "dialogue_word_ratio"),
    ]
    out: dict[str, list[float]] = {}
    for name, src, col in specs:
        df = _as_sent(src)
        if df.empty or col not in df.columns or "sentence_id" not in df.columns:
            continue
        merged = base.merge(
            df[["sentence_id", col]].drop_duplicates("sentence_id"),
            on="sentence_id",
            how="left",
        )
        out[name] = merged[col].astype(float).fillna(0.0).tolist()
    # Individual emotion labels when present
    emo = _as_sent(emotion)
    if not emo.empty:
        for lab in (
            "anger",
            "disgust",
            "fear",
            "joy",
            "neutral",
            "sadness",
            "surprise",
        ):
            if lab in emo.columns and "sentence_id" in emo.columns:
                merged = base.merge(
                    emo[["sentence_id", lab]].drop_duplicates("sentence_id"),
                    on="sentence_id",
                    how="left",
                )
                out[f"emotion_{lab}"] = merged[lab].astype(float).fillna(0.0).tolist()
    return out


def _normalize_positions(pos: np.ndarray) -> np.ndarray:
    p = np.asarray(pos, dtype=float)
    if p.size == 0:
        return p
    pmin, pmax = float(np.nanmin(p)), float(np.nanmax(p))
    if pmax > 1.0 or pmin < 0.0 or (pmax - pmin) < 1e-12:
        if pmax > pmin:
            return (p - pmin) / (pmax - pmin)
        return np.linspace(0.0, 1.0, len(p))
    return p


def _bin_arcs(trajectory: pd.DataFrame, names: Sequence[str], *, n_bins: int) -> pd.DataFrame:
    n_bins = max(1, int(n_bins))
    edges = np.linspace(0, 1, n_bins + 1)
    pos = trajectory["position_norm"].astype(float).values
    rows: list[dict[str, Any]] = []
    for name in names:
        vals = trajectory[name].astype(float).values
        for b in range(n_bins):
            hi = edges[b + 1] if b < n_bins - 1 else edges[b + 1] + 1e-12
            mask = (pos >= edges[b]) & (pos < hi)
            if not np.any(mask):
                mean_v = np.nan
                count = 0
            else:
                with np.errstate(all="ignore"):
                    mean_v = float(np.nanmean(vals[mask]))
                if not np.isfinite(mean_v):
                    mean_v = np.nan
                count = int(mask.sum())
            rows.append(
                {
                    "arc": name,
                    "bin": b,
                    "position_norm": float((edges[b] + edges[b + 1]) / 2),
                    "value": mean_v,
                    "n_points": count,
                    "kind": "measurement",
                }
            )
    return pd.DataFrame(rows)


def _match_shapes(series: np.ndarray) -> list[dict[str, Any]]:
    series = np.asarray(series, dtype=float)
    if series.size == 0:
        return []
    finite = series[np.isfinite(series)]
    if finite.size < 5:
        # Too short for reliable shape match — do not invent confidence.
        return []
    if float(np.nanstd(finite)) < 1e-9:
        return [{"template": "flat", "similarity": 1.0}]
    target_len = 50
    x_old = np.linspace(0, 1, len(series))
    x_new = np.linspace(0, 1, target_len)
    resampled = np.interp(x_new, x_old, np.nan_to_num(series, nan=float(np.nanmean(finite))))
    resampled = zscore(resampled.tolist())
    matches: list[dict[str, Any]] = []
    for name in PRIMARY_TEMPLATES:
        tmpl_raw = ARC_TEMPLATES[name]
        if float(np.std(tmpl_raw)) < 1e-9:
            # Flat template: similarity is high when series is also near-flat
            sim = 1.0 if float(np.std(resampled)) < 1e-9 else 0.0
        else:
            tmpl = zscore(tmpl_raw.tolist())
            with np.errstate(invalid="ignore", divide="ignore"):
                sim = float(np.corrcoef(resampled, tmpl)[0, 1])
            if np.isnan(sim):
                sim = 0.0
        matches.append({"template": name, "similarity": sim})
    matches.sort(key=lambda m: m["similarity"], reverse=True)
    return matches


def _sim_confidence(sim: float) -> str:
    if sim >= 0.75:
        return "high"
    if sim >= 0.55:
        return "moderate"
    if sim >= 0.35:
        return "low"
    return "very_low"


def _external_change_points(
    change_points: Any,
    pos_norm: np.ndarray,
) -> pd.DataFrame:
    if isinstance(change_points, Mapping):
        df = change_points.get("combined")
        if not isinstance(df, pd.DataFrame):
            df = change_points.get("individual", pd.DataFrame())
    elif isinstance(change_points, pd.DataFrame):
        df = change_points
    else:
        return pd.DataFrame()
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if "position_norm" not in out.columns:
        if "position" in out.columns:
            out["position_norm"] = out["position"]
        elif "index" in out.columns and len(pos_norm):
            idx = out["index"].astype(int).clip(0, len(pos_norm) - 1)
            out["position_norm"] = [float(pos_norm[i]) for i in idx]
    out["kind"] = "measurement"
    out["source"] = "external_change_points"
    return out


def _empty(book_id: str | None) -> dict[str, Any]:
    return {
        "trajectory": pd.DataFrame(),
        "binned": pd.DataFrame(),
        "shapes": pd.DataFrame(),
        "change_point_map": pd.DataFrame(),
        "arcs": {},
        "positions": [],
        "summary": pd.DataFrame(),
        "templates": {k: ARC_TEMPLATES[k].tolist() for k in PRIMARY_TEMPLATES},
        "meta": {"kind": "measurement", "status": "empty", "book_id": book_id},
    }
