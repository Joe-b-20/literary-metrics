"""Shared types and helpers for analysis modules.

These utilities normalize structured text units into consistent records and
provide aggregation, smoothing, and safe-execution helpers used across modules.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Include typographic apostrophes so contractions like don't / don’t stay one token.
_APOSTROPHE_CLASS = "'\u2018\u2019"  # ' ‘ ’
WORD_RE = re.compile(rf"\b[\w{_APOSTROPHE_CLASS}]+\b", re.UNICODE)
SENTENCE_END_RE = re.compile(r"[.!?]+")
SCENE_BREAK_RE = re.compile(
    r"(?m)^\s*(?:\*{3,}|\*{1,3}|#{3,}|\u2022{3,}|\.{3,}|—{2,}|-{3,}|_{3,})\s*$"
)

# Paired quotation marks for span extraction (open, close).
QUOTE_PAIRS: list[tuple[str, str]] = [
    ('"', '"'),
    ("\u201c", "\u201d"),  # “ ”
    ("\u2018", "\u2019"),  # ‘ ’ (’ also used as apostrophe)
    ("«", "»"),
    ("「", "」"),
    ("『", "』"),
]

# Always-count quotation glyphs (never mid-word apostrophes).
DOUBLE_QUOTATION_CHARS = frozenset('"\u201c\u201d«»「」『』‹›')
# May be quotes OR apostrophes; mid-word uses are excluded by count_quotation_marks.
SINGLE_QUOTATION_CHARS = frozenset("'\u2018\u2019")
QUOTATION_CHARS = DOUBLE_QUOTATION_CHARS | SINGLE_QUOTATION_CHARS


def _is_midword_apostrophe(text: str, index: int) -> bool:
    """True when text[index] is an apostrophe between alphanumeric characters."""
    if index < 0 or index >= len(text):
        return False
    if text[index] not in SINGLE_QUOTATION_CHARS:
        return False
    prev_c = text[index - 1] if index > 0 else ""
    next_c = text[index + 1] if index + 1 < len(text) else ""
    return prev_c.isalnum() and next_c.isalnum()


def count_quotation_marks(text: str) -> int:
    """Count quotation marks; do not count apostrophes inside words."""
    n = 0
    for i, ch in enumerate(text or ""):
        if ch in DOUBLE_QUOTATION_CHARS:
            n += 1
        elif ch in SINGLE_QUOTATION_CHARS and not _is_midword_apostrophe(text, i):
            n += 1
    return n


def extract_quoted_spans(text: str, *, allow_unclosed: bool = False) -> list[str]:
    """Extract quoted spans using paired quotation marks (heuristic).

    For curly/straight single-quote pairs, mid-word apostrophes are skipped when
    searching for a closer so contractions do not terminate spans early.
    """
    text = text or ""
    spans: list[str] = []
    for open_q, close_q in QUOTE_PAIRS:
        i = 0
        while i < len(text):
            start = text.find(open_q, i)
            if start < 0:
                break
            # Opening curly/straight single that is a mid-word apostrophe is not a quote.
            if open_q in SINGLE_QUOTATION_CHARS and _is_midword_apostrophe(text, start):
                i = start + len(open_q)
                continue
            end = _find_quote_close(text, open_q, close_q, start + len(open_q))
            if end < 0:
                if allow_unclosed:
                    span = text[start + len(open_q) :].strip()
                    if span:
                        spans.append(span)
                break
            span = text[start + len(open_q) : end].strip()
            if span:
                spans.append(span)
            i = end + len(close_q)
    # Deduplicate while preserving order
    return list(dict.fromkeys(spans))


def _find_quote_close(text: str, open_q: str, close_q: str, search_from: int) -> int:
    """Find closing quote index; skip mid-word apostrophes for single-quote pairs."""
    i = search_from
    single_pair = open_q in SINGLE_QUOTATION_CHARS and close_q in SINGLE_QUOTATION_CHARS
    while i < len(text):
        end = text.find(close_q, i)
        if end < 0:
            return -1
        if single_pair and _is_midword_apostrophe(text, end):
            i = end + len(close_q)
            continue
        return end
    return -1


@dataclass
class TextUnit:
    """Minimal structured text unit accepted by analysis modules."""

    text: str
    sentence_id: str | None = None
    paragraph_id: str | None = None
    chapter_id: str | None = None
    position: float | None = None
    char_offset: int | None = None
    token_count: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d


def _first_present(*values: Any) -> Any:
    """Return the first value that is not None/blank (0 / 0.0 are valid)."""
    for v in values:
        if v is None:
            continue
        if isinstance(v, str) and v == "":
            continue
        return v
    return None


def to_unit(obj: Any) -> TextUnit:
    """Convert a dict/dataclass/object into a TextUnit."""
    if isinstance(obj, TextUnit):
        return obj
    if is_dataclass(obj) and not isinstance(obj, type):
        data = asdict(obj)
        return TextUnit(
            text=str(data.get("text", "")),
            sentence_id=_as_opt_str(_first_present(data.get("sentence_id"), data.get("id"))),
            paragraph_id=_as_opt_str(data.get("paragraph_id")),
            chapter_id=_as_opt_str(_first_present(data.get("chapter_id"), data.get("section_id"))),
            position=_as_opt_float(_first_present(data.get("position"), data.get("norm_position"))),
            char_offset=_as_opt_int(_first_present(data.get("char_offset"), data.get("offset"))),
            token_count=_as_opt_int(data.get("token_count")),
            metadata={k: v for k, v in data.items() if k not in {
                "text", "sentence_id", "id", "paragraph_id", "chapter_id",
                "section_id", "position", "norm_position", "char_offset",
                "offset", "token_count",
            }},
        )
    if isinstance(obj, Mapping):
        return TextUnit(
            text=str(obj.get("text", "")),
            sentence_id=_as_opt_str(_first_present(obj.get("sentence_id"), obj.get("id"))),
            paragraph_id=_as_opt_str(obj.get("paragraph_id")),
            chapter_id=_as_opt_str(_first_present(obj.get("chapter_id"), obj.get("section_id"))),
            position=_as_opt_float(_first_present(obj.get("position"), obj.get("norm_position"))),
            char_offset=_as_opt_int(_first_present(obj.get("char_offset"), obj.get("offset"))),
            token_count=_as_opt_int(obj.get("token_count")),
            metadata=dict(obj.get("metadata") or {}),
        )
    text = getattr(obj, "text", str(obj))
    return TextUnit(
        text=str(text),
        sentence_id=_as_opt_str(
            _first_present(getattr(obj, "sentence_id", None), getattr(obj, "id", None))
        ),
        paragraph_id=_as_opt_str(getattr(obj, "paragraph_id", None)),
        chapter_id=_as_opt_str(
            _first_present(getattr(obj, "chapter_id", None), getattr(obj, "section_id", None))
        ),
        position=_as_opt_float(
            _first_present(getattr(obj, "position", None), getattr(obj, "norm_position", None))
        ),
        char_offset=_as_opt_int(
            _first_present(getattr(obj, "char_offset", None), getattr(obj, "offset", None))
        ),
        token_count=_as_opt_int(getattr(obj, "token_count", None)),
    )


def normalize_units(units: Sequence[Any] | None) -> list[TextUnit]:
    """Normalize a sequence of text units and assign stable IDs/positions."""
    if not units:
        return []
    out: list[TextUnit] = []
    n = len(units)
    for i, raw in enumerate(units):
        try:
            u = to_unit(raw)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Skipping malformed text unit at index %s: %s", i, exc)
            continue
        if u.sentence_id is None:
            u.sentence_id = f"s{i:06d}"
        if u.position is None:
            u.position = (i / (n - 1)) if n > 1 else 0.0
        out.append(u)
    return out


def units_to_frame(units: Sequence[TextUnit]) -> pd.DataFrame:
    """Convert text units to a DataFrame suitable for parquet."""
    rows = []
    for u in units:
        rows.append(
            {
                "sentence_id": u.sentence_id,
                "paragraph_id": u.paragraph_id,
                "chapter_id": u.chapter_id,
                "position": u.position,
                "char_offset": u.char_offset,
                "text": u.text,
                "n_chars": len(u.text or ""),
                "n_words": len(tokenize_words(u.text or "")),
            }
        )
    return pd.DataFrame(rows)


def tokenize_words(text: str) -> list[str]:
    """Simple Unicode word tokenizer (measurement, not linguistic truth)."""
    return WORD_RE.findall(text or "")


def safe_divide(numer: float, denom: float, default: float = 0.0) -> float:
    """Return numer/denom, or ``default`` when the ratio is undefined."""
    if numer is None or denom is None:
        return default
    try:
        n = float(numer)
        d = float(denom)
    except (TypeError, ValueError):
        return default
    if d == 0.0 or math.isnan(d) or math.isinf(d) or math.isnan(n):
        return default
    return n / d


def coefficient_of_variation(values: Sequence[float]) -> float:
    """Population CV (std/mean); 0 when empty or mean ~ 0."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0
    mu = float(np.mean(arr))
    if abs(mu) < 1e-12 or math.isnan(mu):
        return 0.0
    return float(np.std(arr) / mu)


def rolling_mean(values: Sequence[float], window: int) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return arr
    w = max(1, int(window))
    if w == 1 or arr.size == 1:
        return arr.copy()
    kernel = np.ones(w) / w
    # Reflect pad to keep length
    pad = w // 2
    padded = np.pad(arr, (pad, w - 1 - pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")[: arr.size]


def zscore(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return arr
    mu = float(np.nanmean(arr))
    sd = float(np.nanstd(arr))
    if sd < 1e-12:
        return np.zeros_like(arr)
    return (arr - mu) / sd


def entropy(probs: Sequence[float], base: float = 2.0) -> float:
    arr = np.asarray(probs, dtype=float)
    arr = arr[arr > 0]
    if arr.size == 0:
        return 0.0
    s = float(arr.sum())
    if s <= 0:
        return 0.0
    p = arr / s
    return float(-np.sum(p * np.log(p) / np.log(base)))


def local_extrema(values: Sequence[float], order: int = 2) -> dict[str, list[int]]:
    """Return indices of local maxima and minima (measurement)."""
    arr = np.asarray(values, dtype=float)
    peaks: list[int] = []
    troughs: list[int] = []
    o = max(1, int(order))
    for i in range(o, len(arr) - o):
        window = arr[i - o : i + o + 1]
        if np.all(arr[i] >= window) and np.any(arr[i] > window):
            peaks.append(i)
        if np.all(arr[i] <= window) and np.any(arr[i] < window):
            troughs.append(i)
    return {"peaks": peaks, "troughs": troughs}


def turning_points(values: Sequence[float], min_delta: float = 0.15) -> list[dict[str, Any]]:
    """Detect sharp reversals in a 1D series."""
    arr = np.asarray(values, dtype=float)
    out: list[dict[str, Any]] = []
    if arr.size < 3:
        return out
    diffs = np.diff(arr)
    for i in range(1, len(diffs)):
        if diffs[i - 1] == 0 or diffs[i] == 0:
            continue
        if diffs[i - 1] * diffs[i] < 0 and abs(diffs[i] - diffs[i - 1]) >= min_delta:
            out.append(
                {
                    "index": i,
                    "value": float(arr[i]),
                    "delta_before": float(diffs[i - 1]),
                    "delta_after": float(diffs[i]),
                    "kind": "measurement",
                }
            )
    return out


def volatility(values: Sequence[float]) -> float:
    arr = np.asarray(values, dtype=float)
    if arr.size < 2:
        return 0.0
    return float(np.nanstd(np.diff(arr)))


def aggregate_by(
    df: pd.DataFrame,
    group_cols: Sequence[str],
    value_cols: Sequence[str],
    how: str = "mean",
) -> pd.DataFrame:
    present = [c for c in group_cols if c in df.columns]
    vals = [c for c in value_cols if c in df.columns]
    if not present or not vals or df.empty:
        return pd.DataFrame()
    grouped = df.groupby(list(present), dropna=False)
    if how == "mean":
        out = grouped[vals].mean().reset_index()
    elif how == "sum":
        out = grouped[vals].sum().reset_index()
    elif how == "median":
        out = grouped[vals].median().reset_index()
    else:
        out = grouped[vals].agg(how).reset_index()
    out["n_units"] = grouped.size().values
    return out


def safe_map(
    items: Iterable[Any],
    fn: Callable[[Any], Any],
    *,
    label: str = "item",
) -> list[Any]:
    """Apply fn to each item; log and skip failures."""
    out: list[Any] = []
    for i, item in enumerate(items):
        try:
            out.append(fn(item))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed processing %s %s: %s", label, i, exc)
    return out


def length_normalize(value: float, length: float, per: float = 1000.0) -> float:
    """Normalize a count by text length (per `per` words/tokens)."""
    return safe_divide(value, length, 0.0) * per


def ensure_dataframe(obj: Any) -> pd.DataFrame:
    if isinstance(obj, pd.DataFrame):
        return obj
    if obj is None:
        return pd.DataFrame()
    if isinstance(obj, list):
        return pd.DataFrame(obj)
    if isinstance(obj, Mapping):
        return pd.DataFrame([obj])
    return pd.DataFrame(obj)


def empty_result(**frames: pd.DataFrame) -> dict[str, Any]:
    result = {k: (v if isinstance(v, pd.DataFrame) else pd.DataFrame()) for k, v in frames.items()}
    result["meta"] = {"status": "empty", "kind": "measurement"}
    return result


def _as_opt_str(v: Any) -> str | None:
    if v is None:
        return None
    return str(v)


def _as_opt_float(v: Any) -> float | None:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _as_opt_int(v: Any) -> int | None:
    if v is None or v == "":
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None
