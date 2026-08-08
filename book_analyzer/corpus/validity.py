"""Comparison-validity metadata for corpus resemblance axes.

A finite score is not automatically trustworthy. Each pairwise comparison
records whether the axis is fully supported, partially supported, unsupported,
or unavailable — and which dimensions / models participated.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np

ComparisonStatus = Literal[
    "fully_supported",
    "partially_supported",
    "unsupported",
    "unavailable",
]

# Fingerprint dims that remain meaningful without English NLP / lexicons.
LANGUAGE_INDEPENDENT_FINGERPRINT_DIMS = frozenset(
    {
        "mean_sentence_length",
        "sentence_length_cv",
        "mean_paragraph_length",
        "lexical_ttr",
        "lexical_mattr",
        "punctuation_rate",
        "dialogue_proportion",
        "pacing_mean",
        "pacing_volatility",
        "scene_break_rate",
    }
)

# Fingerprint dims that depend on English lexicons, spaCy, VADER, or the
# English emotion classifier.
LANGUAGE_DEPENDENT_FINGERPRINT_DIMS = frozenset(
    {
        "function_word_rate",
        "syntax_depth_mean",
        "clause_density_mean",
        "pronoun_rate",
        "pos_noun_prop",
        "pos_verb_prop",
        "pos_adj_prop",
        "emotion_range",
        "emotion_entropy_mean",
        "sentiment_volatility",
        "fragment_rate",
        "passive_rate",
        "negation_rate",
        "modal_rate",
    }
)

# Pacing components that do not require English-only auxiliaries.
LANGUAGE_INDEPENDENT_PACING_COMPONENTS = frozenset(
    {
        "short_sentence_signal",
        "short_paragraph_signal",
        "dialogue_density",
        "punctuation_intensity",
        "scene_break_signal",
    }
)

LANGUAGE_DEPENDENT_PACING_COMPONENTS = frozenset(
    {
        "low_syntax_complexity",
        "sentiment_volatility",
        "emotion_volatility",
    }
)


@dataclass
class ComparisonValidity:
    """Machine-readable trust record for one pairwise axis score."""

    book_a: str
    book_b: str
    axis: str
    score: float | None
    status: ComparisonStatus
    dimensions_available: list[str] = field(default_factory=list)
    dimensions_expected: list[str] = field(default_factory=list)
    coverage_fraction: float | None = None
    models: dict[str, Any] = field(default_factory=dict)
    language_compatibility: str | None = None
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _finite(value: Any) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def coverage(available: Sequence[str], expected: Sequence[str]) -> float | None:
    if not expected:
        return None
    avail = set(available)
    return float(sum(1 for e in expected if e in avail) / len(expected))


def status_from_coverage(
    *,
    available: Sequence[str],
    expected: Sequence[str],
    min_full: float = 0.99,
    min_partial: float = 0.35,
) -> ComparisonStatus:
    frac = coverage(available, expected)
    if frac is None:
        return "unavailable"
    if frac <= 0.0 or not available:
        return "unavailable"
    if frac >= min_full:
        return "fully_supported"
    if frac >= min_partial:
        return "partially_supported"
    return "unsupported"


def shared_finite_dims(
    names_a: Sequence[str] | None,
    values_a: np.ndarray | None,
    names_b: Sequence[str] | None,
    values_b: np.ndarray | None,
) -> list[str]:
    if values_a is None or values_b is None:
        return []
    a = np.asarray(values_a, dtype=np.float64).ravel()
    b = np.asarray(values_b, dtype=np.float64).ravel()
    n = min(a.size, b.size)
    if n == 0:
        return []
    out: list[str] = []
    for i in range(n):
        if not (np.isfinite(a[i]) and np.isfinite(b[i])):
            continue
        if names_a and i < len(names_a):
            name = str(names_a[i])
        elif names_b and i < len(names_b):
            name = str(names_b[i])
        else:
            name = f"dim_{i}"
        out.append(name)
    return out


def languages_compatible(lang_a: str | None, lang_b: str | None) -> str:
    if not lang_a or not lang_b:
        return "unknown"
    a = str(lang_a).strip().lower().split("-")[0]
    b = str(lang_b).strip().lower().split("-")[0]
    if a == b:
        return "same_language"
    return "cross_language"


def merge_validity_into_row(
    row: Mapping[str, Any],
    validity: ComparisonValidity,
) -> dict[str, Any]:
    out = dict(row)
    out.update(
        {
            "status": validity.status,
            "dimensions_available": list(validity.dimensions_available),
            "dimensions_expected": list(validity.dimensions_expected),
            "coverage_fraction": validity.coverage_fraction,
            "models": validity.models,
            "language_compatibility": validity.language_compatibility,
            "validity_reason": validity.reason,
        }
    )
    # Unsupported / unavailable must not keep a misleading finite score.
    if validity.status in {"unsupported", "unavailable"}:
        out["score"] = float("nan")
        out["weighted_score"] = float("nan")
    return out
