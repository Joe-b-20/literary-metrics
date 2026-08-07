"""Shared helpers for report generation."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from importlib.resources import files as pkg_files
from pathlib import Path
from typing import Any

import pandas as pd


@lru_cache(maxsize=1)
def _reporting_package_root() -> Path:
    """Filesystem path to the installed ``book_analyzer.reporting`` package."""
    root = pkg_files("book_analyzer.reporting")
    return Path(str(root))


@lru_cache(maxsize=1)
def get_template_dir() -> Path:
    """Directory of Jinja report templates shipped as package data."""
    return _reporting_package_root() / "templates"


@lru_cache(maxsize=1)
def get_static_dir() -> Path:
    """Directory of static assets (e.g. plotly.min.js) shipped as package data."""
    return _reporting_package_root() / "static"


# Public aliases used across the reporting package.
TEMPLATE_DIR = get_template_dir()
STATIC_DIR = get_static_dir()
# Repo root when running from a source checkout (editable install); may not exist
# for a plain wheel install under site-packages.
REPO_ROOT = Path(__file__).resolve().parents[2]


def as_records(data: Any) -> list[dict[str, Any]]:
    """Normalize DataFrame / list / dict into a list of row dicts."""
    if data is None:
        return []
    if isinstance(data, pd.DataFrame):
        if data.empty:
            return []
        return data.to_dict(orient="records")
    if isinstance(data, Mapping):
        # Single mapping or nested findings blob
        if all(not isinstance(v, (list, dict, pd.DataFrame)) for v in data.values()):
            return [dict(data)]
        return [dict(data)]
    if isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
        out: list[dict[str, Any]] = []
        for item in data:
            if isinstance(item, Mapping):
                out.append(dict(item))
            else:
                out.append({"value": item})
        return out
    return [{"value": data}]


def as_dataframe(data: Any, columns: Sequence[str] | None = None) -> pd.DataFrame:
    """Coerce findings payloads into a DataFrame."""
    if data is None:
        return pd.DataFrame(columns=list(columns) if columns else None)
    if isinstance(data, pd.DataFrame):
        return data.copy()
    if isinstance(data, Mapping):
        # Column-oriented dict of equal-length lists
        values = list(data.values())
        if values and all(isinstance(v, (list, tuple)) for v in values):
            try:
                return pd.DataFrame(data)
            except ValueError:
                pass
        return pd.DataFrame([dict(data)])
    if isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
        return pd.DataFrame(list(data))
    return pd.DataFrame({"value": [data]})


def safe_float(value: Any, default: float | None = None) -> float | None:
    try:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return default
        if isinstance(value, Mapping):
            unwrapped = unwrap_metadata_value(value)
            if unwrapped is None or unwrapped is value:
                return default
            return safe_float(unwrapped, default)
        return float(value)
    except (TypeError, ValueError):
        return default


def pick_column(df: pd.DataFrame, candidates: Sequence[str]) -> str | None:
    lower = {c.lower(): c for c in df.columns}
    for name in candidates:
        if name in df.columns:
            return name
        if name.lower() in lower:
            return lower[name.lower()]
    return None


def numeric_series(df: pd.DataFrame, candidates: Sequence[str]) -> pd.Series:
    col = pick_column(df, candidates)
    if col is None or df.empty:
        return pd.Series(dtype=float)
    return pd.to_numeric(df[col], errors="coerce")


def position_series(df: pd.DataFrame) -> pd.Series:
    """Prefer normalized position; fall back to index order."""
    for candidates in (
        ("position", "norm_pos", "normalized_position", "book_position"),
        ("chapter_index", "chapter_ord", "ord", "index"),
    ):
        col = pick_column(df, candidates)
        if col is not None:
            s = pd.to_numeric(df[col], errors="coerce")
            if s.notna().any():
                return s
    return pd.Series(range(len(df)), index=df.index, dtype=float)


def unwrap_metadata_value(value: Any) -> Any:
    """Resolve a MetadataValue-shaped dict (``{"normalized": ..., "original": ...}``) to a scalar.

    EPUB metadata fields are commonly stored as ``{"normalized": ..., "original": ...}``
    pairs (see ``book_analyzer.models.metadata.MetadataValue``). This unwraps that shape
    (recursively, in case of nesting) and leaves any other value untouched.
    """
    if isinstance(value, Mapping):
        for key in ("normalized", "original", "value"):
            if key in value and value[key] not in (None, ""):
                return unwrap_metadata_value(value[key])
        return None
    return value


def stringify_metadata(value: Any, default: Any = "") -> Any:
    """Render a metadata field (scalar, MetadataValue dict, or list of either) as plain text.

    Used anywhere a title/author/language/etc. sourced from book metadata is displayed,
    so callers never leak a raw ``{"normalized": ..., "original": ...}`` dict repr.
    """
    if value is None:
        return default
    if isinstance(value, Mapping):
        return stringify_metadata(unwrap_metadata_value(value), default)
    if isinstance(value, (list, tuple)):
        parts = [stringify_metadata(v) for v in value]
        joined = ", ".join(p for p in parts if p)
        return joined or default
    text = str(value).strip()
    return text or default


def truncate_text(text: str | None, max_chars: int = 220) -> str:
    if not text:
        return ""
    text = " ".join(str(text).split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"


def write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return path


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def first_present(mapping: Mapping[str, Any], keys: Iterable[str], default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def unavailable_note(metric: str, reason: str | None = None) -> str:
    base = f"Measurements for {metric} are unavailable."
    if reason:
        return f"{base} {reason}"
    return base


def deep_get(mapping: Mapping[str, Any], *path: str, default: Any = None) -> Any:
    cur: Any = mapping
    for key in path:
        if not isinstance(cur, Mapping) or key not in cur:
            return default
        cur = cur[key]
    return cur


def coalesce_data(*candidates: Any) -> Any:
    """Return the first candidate that is not None / empty-like for tables.

    Unlike ``a or b``, this does not evaluate DataFrame truthiness.
    Empty DataFrames are skipped so callers can fall through to alternates.
    """
    for value in candidates:
        if value is None:
            continue
        if isinstance(value, pd.DataFrame):
            if not value.empty:
                return value
            continue
        if isinstance(value, (list, tuple, dict, str)) and len(value) == 0:
            continue
        return value
    return None
