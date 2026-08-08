"""Cross-book corpus comparison.

Compares books along semantic, stylistic, topic, emotional-arc, pacing, and
lexical axes. All resemblance statements include an explicit resemblance type
and account for length differences. Embedding proximity is never presented as
a complete literary judgment.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ResemblanceType = Literal[
    "semantic",
    "stylistic",
    "topic",
    "emotional_arc",
    "pacing",
    "lexical",
    "composite",
]

_SKLEARN = True
try:
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics.pairwise import cosine_similarity as sk_cosine
    from sklearn.preprocessing import StandardScaler
except ImportError:  # pragma: no cover
    _SKLEARN = False
    sk_cosine = None  # type: ignore[assignment]
    AgglomerativeClustering = None  # type: ignore[misc, assignment]
    StandardScaler = None  # type: ignore[misc, assignment]


@dataclass
class BookFeatures:
    """Length-aware feature bundle for one book."""

    book_id: str
    n_words: int = 0
    n_sentences: int = 0
    embedding: np.ndarray | None = None
    fingerprint: np.ndarray | None = None  # stylistic vector
    topic_histogram: np.ndarray | None = None
    emotion_arc: np.ndarray | None = None  # sequence, will be resampled
    pacing_arc: np.ndarray | None = None
    lexical_vector: np.ndarray | None = None  # e.g. function-word / POS shares
    meta: dict[str, Any] = field(default_factory=dict)

    def length_weight(self, other: BookFeatures) -> float:
        """Down-weight comparisons between very different lengths."""
        a = max(self.n_words, 1)
        b = max(other.n_words, 1)
        ratio = min(a, b) / max(a, b)
        # Soft floor so short vs long still contributes a little.
        return float(0.25 + 0.75 * ratio)


@dataclass
class PairComparison:
    book_a: str
    book_b: str
    resemblance_type: ResemblanceType
    score: float
    length_weight: float
    weighted_score: float
    explanation: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "book_a": self.book_a,
            "book_b": self.book_b,
            "resemblance_type": self.resemblance_type,
            "score": self.score,
            "length_weight": self.length_weight,
            "weighted_score": self.weighted_score,
            "explanation": self.explanation,
            "details": (
                json.dumps(self.details, ensure_ascii=False, default=str)
                if self.details
                else None
            ),
            "caveat": (
                "Scores measure the named resemblance type only; "
                "embedding proximity is not a complete literary judgment."
            ),
        }


@dataclass
class CorpusComparisonResult:
    comparisons: pd.DataFrame
    similarity_matrices: dict[str, pd.DataFrame]
    clusters: pd.DataFrame
    nearest_neighbors: pd.DataFrame
    outliers: pd.DataFrame
    distinguishing_features: pd.DataFrame
    meta: dict[str, Any] = field(default_factory=dict)

    def to_meta(self) -> dict[str, Any]:
        return {
            "n_books": self.meta.get("n_books"),
            "resemblance_types": list(self.similarity_matrices.keys()),
            **self.meta,
        }


def compare_corpus(
    book_profiles: Sequence[BookFeatures | Mapping[str, Any]],
    *,
    n_clusters: int | None = None,
    top_k_neighbors: int = 5,
    outlier_z: float = 2.0,
    as_result: bool = False,
) -> dict[str, Any] | CorpusComparisonResult:
    """Compare books on semantic/stylistic/topic/emotional-arc/pacing/lexical axes.

    Accepts ``BookFeatures`` instances or book profile dicts (as produced by the
    pipeline). Returns a dict with DataFrames for persistence; pass
    ``as_result=True`` for the dataclass form.
    """
    book_list = [_coerce_book(b) for b in book_profiles]
    ids = [b.book_id for b in book_list]
    n = len(book_list)
    empty_meta = {
        "n_books": 0,
        "interpretation": (
            "Each resemblance_type names the measurement axis. "
            "Do not treat composite or semantic scores as overall literary sameness."
        ),
    }
    if n == 0:
        empty = {
            "comparisons": pd.DataFrame(),
            "similarity": {},
            "similarity_matrices": {},
            "clusters": pd.DataFrame(),
            "nearest_neighbors": pd.DataFrame(),
            "outliers": pd.DataFrame(),
            "distinguishing_features": pd.DataFrame(),
            "fingerprints": pd.DataFrame(),
            "patterns": {},
            "meta": empty_meta,
        }
        if as_result:
            return CorpusComparisonResult(
                comparisons=empty["comparisons"],
                similarity_matrices={},
                clusters=empty["clusters"],
                nearest_neighbors=empty["nearest_neighbors"],
                outliers=empty["outliers"],
                distinguishing_features=empty["distinguishing_features"],
                meta=empty_meta,
            )
        return empty

    matrices: dict[str, pd.DataFrame] = {}
    pair_rows: list[dict[str, Any]] = []

    axes: list[tuple[ResemblanceType, str]] = [
        ("semantic", "embedding"),
        ("stylistic", "fingerprint"),
        ("topic", "topic_histogram"),
        ("emotional_arc", "emotion_arc"),
        ("pacing", "pacing_arc"),
        ("lexical", "lexical_vector"),
    ]

    for resemblance, attr in axes:
        mat = _similarity_matrix(book_list, attr, resemblance)
        matrices[resemblance] = mat
        pair_rows.extend(_pairs_from_matrix(mat, resemblance, book_list))

    composite = _composite_matrix(matrices, ids)
    matrices["composite"] = composite
    pair_rows.extend(_pairs_from_matrix(composite, "composite", book_list))

    comparisons = pd.DataFrame(pair_rows)
    clusters = _cluster_books(composite, ids, n_clusters=n_clusters)
    neighbors = _nearest_neighbors(composite, ids, top_k=top_k_neighbors)
    outliers = _corpus_outliers(composite, ids, book_list, z_threshold=outlier_z)
    distinguishing = _distinguishing_features(book_list)
    fingerprints = _fingerprint_table(book_list)

    meta = {
        "n_books": n,
        "sklearn": _SKLEARN,
        "interpretation": (
            "Each resemblance_type names the measurement axis. "
            "Do not treat composite or semantic scores as overall literary sameness."
        ),
        "length_aware": True,
    }
    result = CorpusComparisonResult(
        comparisons=comparisons,
        similarity_matrices=matrices,
        clusters=clusters,
        nearest_neighbors=neighbors,
        outliers=outliers,
        distinguishing_features=distinguishing,
        meta=meta,
    )
    if as_result:
        return result
    return {
        "comparisons": comparisons,
        "similarity": {k: v.to_dict() for k, v in matrices.items()},
        "similarity_matrices": matrices,
        "clusters": clusters,
        "nearest_neighbors": neighbors,
        "outliers": outliers,
        "distinguishing_features": distinguishing,
        "fingerprints": fingerprints,
        "patterns": {
            "n_clusters": int(clusters["cluster"].nunique()) if not clusters.empty and "cluster" in clusters.columns else 0,
            "n_outliers": int(len(outliers)),
        },
        "meta": meta,
    }


def _coerce_scalar_number(value: Any, default: int = 0) -> int:
    """Best-effort int for profile fields that may be MetadataValue dicts."""
    if value is None or value == "":
        return default
    if isinstance(value, Mapping):
        for key in ("normalized", "original", "value"):
            if key in value and value[key] not in (None, ""):
                return _coerce_scalar_number(value[key], default=default)
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _coerce_book(obj: BookFeatures | Mapping[str, Any]) -> BookFeatures:
    if isinstance(obj, BookFeatures):
        return obj
    if not isinstance(obj, Mapping):
        raise TypeError(f"Expected BookFeatures or dict, got {type(obj)}")
    book_id = str(obj.get("book_id") or obj.get("id") or "unknown")
    meta = obj.get("metadata") if isinstance(obj.get("metadata"), Mapping) else {}
    # Prefer explicit 0 over falling through via ``or`` (0 is falsy).
    n_words = obj.get("n_words")
    if n_words is None:
        n_words = meta.get("n_words")
    n_words = _coerce_scalar_number(n_words, default=0)
    n_sentences = obj.get("n_sentences")
    if n_sentences is None:
        n_sentences = meta.get("n_sentences")
    n_sentences = _coerce_scalar_number(n_sentences, default=0)

    emb = obj.get("book_embedding") or obj.get("embedding")
    fp = obj.get("fingerprint") or obj.get("stylistic_fingerprint")
    fp_vec = None
    if isinstance(fp, Mapping):
        vec = fp.get("vector")
        if isinstance(vec, Mapping) and "values" in vec:
            fp_vec = vec["values"]
        elif isinstance(vec, (list, np.ndarray)):
            fp_vec = vec
        elif "dimensions" in fp:
            dims = fp["dimensions"]
            if isinstance(dims, list):
                fp_vec = dims  # _as_1d unwraps {value: ...} records
            elif isinstance(dims, Mapping):
                fp_vec = dims
        else:
            # Flat mapping of dimension → number / {value: ...}
            numericish = {
                k: v
                for k, v in fp.items()
                if k not in {"meta", "documentation", "available", "n_words"}
            }
            if numericish:
                fp_vec = numericish
    elif isinstance(fp, (list, np.ndarray)):
        fp_vec = fp

    topic = obj.get("topic_histogram") or obj.get("topic_shares")
    emotion_arc = obj.get("emotion_arc") or obj.get("emotional_arc")
    pacing_arc = obj.get("pacing_arc")
    arcs = obj.get("arcs")
    if isinstance(arcs, Mapping):
        if emotion_arc is None and "emotion" in arcs:
            emotion_arc = arcs["emotion"]
        if emotion_arc is None and "emotion_intensity" in arcs:
            emotion_arc = arcs["emotion_intensity"]
        if pacing_arc is None and "pacing" in arcs:
            pacing_arc = arcs["pacing"]
    lexical = obj.get("lexical_vector") or obj.get("lexical")

    return book_features_from_artifacts(
        book_id,
        embedding=emb,
        fingerprint=fp_vec,
        topic_shares=topic,
        emotion_series=list(emotion_arc) if emotion_arc is not None else None,
        pacing_series=list(pacing_arc) if pacing_arc is not None else None,
        lexical=list(lexical.values()) if isinstance(lexical, Mapping) else lexical,
        n_words=n_words,
        n_sentences=n_sentences,
    )


def _fingerprint_table(books: Sequence[BookFeatures]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for b in books:
        row: dict[str, Any] = {"book_id": b.book_id, "n_words": b.n_words, "n_sentences": b.n_sentences}
        if b.fingerprint is not None:
            names = b.meta.get("fingerprint_dim_names") if isinstance(b.meta, Mapping) else None
            for i, v in enumerate(np.asarray(b.fingerprint, dtype=float).ravel()):
                label = names[i] if names and i < len(names) else str(i)
                row[f"fp_{label}"] = float(v)
        rows.append(row)
    return pd.DataFrame(rows)


def book_features_from_artifacts(
    book_id: str,
    *,
    embedding: np.ndarray | None = None,
    fingerprint: Mapping[str, float] | np.ndarray | None = None,
    fingerprint_dim_names: Sequence[str] | None = None,
    topic_shares: Mapping[int, float] | np.ndarray | None = None,
    emotion_series: Sequence[float] | None = None,
    pacing_series: Sequence[float] | None = None,
    lexical: Mapping[str, float] | np.ndarray | None = None,
    n_words: int = 0,
    n_sentences: int = 0,
    extra_meta: Mapping[str, Any] | None = None,
) -> BookFeatures:
    """Convenience constructor normalizing heterogeneous artifact inputs.

    ``fingerprint`` may be a raw ``np.ndarray`` that already carries ``NaN``
    for dimensions unavailable on this book (e.g. corpus-wide z-scored
    values, name-aligned across books). ``np.ndarray`` input is passed
    through as-is by :func:`_as_1d` so those ``NaN`` placeholders survive;
    only ``Mapping``/``Sequence`` input has missing values filtered out.
    ``fingerprint_dim_names`` records the dimension name for each position so
    downstream tables (:func:`_fingerprint_table`) can label columns by name
    instead of by position.
    """
    meta: dict[str, Any] = dict(extra_meta or {})
    if fingerprint_dim_names:
        meta["fingerprint_dim_names"] = list(fingerprint_dim_names)
    return BookFeatures(
        book_id=book_id,
        n_words=n_words,
        n_sentences=n_sentences,
        embedding=_as_1d(embedding),
        fingerprint=_as_1d(fingerprint),
        topic_histogram=_as_1d(topic_shares),
        emotion_arc=_as_1d(emotion_series),
        pacing_arc=_as_1d(pacing_series),
        lexical_vector=_as_1d(lexical),
        meta=meta,
    )


def zscore_by_name(
    per_book_values: Mapping[str, Mapping[str, float | None]],
) -> tuple[list[str], dict[str, np.ndarray]]:
    """Corpus-wide per-dimension z-score, aligned by name across books.

    Each named dimension is standardized independently using the
    :class:`~sklearn.preprocessing.StandardScaler` imported at module level,
    fit only on the books that actually reported that dimension. Dimensions
    a book never reported are ``NaN`` in its output vector — never silently
    zeroed — and dimensions with fewer than two observed books cannot be
    standardized and stay ``NaN`` for every book. Alignment is by dimension
    *name*, so books that lack a dimension entirely still get a vector of
    the same length/order as every other book.
    """
    names = sorted({k for vals in per_book_values.values() for k in vals})
    book_ids = list(per_book_values.keys())
    mat = np.full((len(book_ids), len(names)), np.nan, dtype=np.float64)
    for i, bid in enumerate(book_ids):
        vals = per_book_values.get(bid) or {}
        for j, name in enumerate(names):
            v = vals.get(name)
            if v is None:
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if np.isfinite(fv):
                mat[i, j] = fv

    out = np.full_like(mat, np.nan)
    for j in range(len(names)):
        col = mat[:, j]
        mask = np.isfinite(col)
        n_valid = int(mask.sum())
        if n_valid < 1:
            continue
        if n_valid == 1:
            # A single observation has no corpus-wide spread; treat it as
            # "at the mean" rather than fabricating a scale.
            out[mask, j] = 0.0
        elif _SKLEARN and StandardScaler is not None:
            scaler = StandardScaler()
            out[mask, j] = scaler.fit_transform(col[mask].reshape(-1, 1)).ravel()
        else:
            mu = float(col[mask].mean())
            sd = float(col[mask].std())
            out[mask, j] = (col[mask] - mu) / sd if sd > 1e-12 else 0.0

    return names, {bid: out[i] for i, bid in enumerate(book_ids)}


# ---------------------------------------------------------------- internals --


def _axis_pair_validity(
    book_a: BookFeatures,
    book_b: BookFeatures,
    resemblance: ResemblanceType,
    *,
    score: float,
    shared_dims: Sequence[str] | None = None,
) -> "ComparisonValidity":
    from book_analyzer.analysis.embedding_policy import semantic_models_compatible
    from book_analyzer.corpus.validity import (
        LANGUAGE_INDEPENDENT_FINGERPRINT_DIMS,
        LANGUAGE_INDEPENDENT_PACING_COMPONENTS,
        ComparisonValidity,
        coverage,
        languages_compatible,
        status_from_coverage,
    )

    lang_a = (book_a.meta or {}).get("language")
    lang_b = (book_b.meta or {}).get("language")
    lang_compat = languages_compatible(
        str(lang_a) if lang_a else None,
        str(lang_b) if lang_b else None,
    )
    models = {
        "book_a": (book_a.meta or {}).get("embedding_model"),
        "book_b": (book_b.meta or {}).get("embedding_model"),
    }

    if resemblance == "semantic":
        ma = (book_a.meta or {}).get("embedding_model")
        mb = (book_b.meta or {}).get("embedding_model")
        if book_a.embedding is None or book_b.embedding is None:
            return ComparisonValidity(
                book_a.book_id,
                book_b.book_id,
                resemblance,
                None,
                "unavailable",
                models=models,
                language_compatibility=lang_compat,
                reason="missing_embedding",
            )
        if not semantic_models_compatible(
            str(ma) if ma else None,
            str(mb) if mb else None,
        ):
            return ComparisonValidity(
                book_a.book_id,
                book_b.book_id,
                resemblance,
                None,
                "unsupported",
                models=models,
                language_compatibility=lang_compat,
                reason="embedding_model_mismatch_or_english_model_on_non_english",
            )
        eng_only_a = bool((book_a.meta or {}).get("embedding_english_only"))
        eng_only_b = bool((book_b.meta or {}).get("embedding_english_only"))
        if (eng_only_a or eng_only_b) and lang_compat == "cross_language":
            return ComparisonValidity(
                book_a.book_id,
                book_b.book_id,
                resemblance,
                None,
                "unsupported",
                models=models,
                language_compatibility=lang_compat,
                reason="english_oriented_embeddings_across_languages",
            )
        return ComparisonValidity(
            book_a.book_id,
            book_b.book_id,
            resemblance,
            score,
            "fully_supported",
            dimensions_available=["book_embedding"],
            dimensions_expected=["book_embedding"],
            coverage_fraction=1.0,
            models=models,
            language_compatibility=lang_compat,
            reason=None,
        )

    if resemblance == "topic":
        space_a = (book_a.meta or {}).get("topic_embedding_model") or (
            book_a.meta or {}
        ).get("embedding_model")
        space_b = (book_b.meta or {}).get("topic_embedding_model") or (
            book_b.meta or {}
        ).get("embedding_model")
        if book_a.topic_histogram is None or book_b.topic_histogram is None:
            return ComparisonValidity(
                book_a.book_id,
                book_b.book_id,
                resemblance,
                None,
                "unavailable",
                models={"book_a": space_a, "book_b": space_b},
                language_compatibility=lang_compat,
                reason="missing_topic_histogram",
            )
        if not semantic_models_compatible(
            str(space_a) if space_a else None,
            str(space_b) if space_b else None,
        ):
            return ComparisonValidity(
                book_a.book_id,
                book_b.book_id,
                resemblance,
                None,
                "unsupported",
                models={"book_a": space_a, "book_b": space_b},
                language_compatibility=lang_compat,
                reason="topic_embedding_space_mismatch",
            )
        return ComparisonValidity(
            book_a.book_id,
            book_b.book_id,
            resemblance,
            score,
            "fully_supported",
            dimensions_available=["topic_histogram"],
            dimensions_expected=["topic_histogram"],
            coverage_fraction=1.0,
            models={"book_a": space_a, "book_b": space_b},
            language_compatibility=lang_compat,
        )

    if resemblance == "lexical":
        if book_a.lexical_vector is None or book_b.lexical_vector is None:
            return ComparisonValidity(
                book_a.book_id,
                book_b.book_id,
                resemblance,
                None,
                "unavailable",
                language_compatibility=lang_compat,
                reason="lexical_vector_unavailable_for_language_or_missing",
            )
        # English function-word / POS vectors only — cross-language is unsupported.
        if lang_compat == "cross_language":
            return ComparisonValidity(
                book_a.book_id,
                book_b.book_id,
                resemblance,
                None,
                "unsupported",
                language_compatibility=lang_compat,
                reason="english_lexical_profile_not_comparable_across_languages",
            )
        lex_ok_a = bool((book_a.meta or {}).get("lexical_supported", True))
        lex_ok_b = bool((book_b.meta or {}).get("lexical_supported", True))
        if not (lex_ok_a and lex_ok_b):
            return ComparisonValidity(
                book_a.book_id,
                book_b.book_id,
                resemblance,
                None,
                "unsupported",
                language_compatibility=lang_compat,
                reason="lexical_profile_not_supported_for_language",
            )
        return ComparisonValidity(
            book_a.book_id,
            book_b.book_id,
            resemblance,
            score,
            "fully_supported",
            dimensions_available=["function_words", "pos_proportions"],
            dimensions_expected=["function_words", "pos_proportions"],
            coverage_fraction=1.0,
            language_compatibility=lang_compat,
        )

    if resemblance == "stylistic":
        names_a = (book_a.meta or {}).get("fingerprint_dim_names") or []
        names_b = (book_b.meta or {}).get("fingerprint_dim_names") or []
        shared = list(shared_dims or [])
        if not shared:
            return ComparisonValidity(
                book_a.book_id,
                book_b.book_id,
                resemblance,
                None,
                "unavailable",
                dimensions_expected=sorted(LANGUAGE_INDEPENDENT_FINGERPRINT_DIMS),
                language_compatibility=lang_compat,
                reason="no_shared_fingerprint_dimensions",
            )
        expected = sorted(LANGUAGE_INDEPENDENT_FINGERPRINT_DIMS)
        # Prefer reporting the independent dims that actually participated.
        independent_used = [d for d in shared if d in LANGUAGE_INDEPENDENT_FINGERPRINT_DIMS]
        status = status_from_coverage(available=independent_used or shared, expected=expected)
        # If only language-dependent dims are shared, do not trust the score.
        if not independent_used and lang_compat == "cross_language":
            status = "unsupported"
        frac = coverage(independent_used or shared, expected)
        return ComparisonValidity(
            book_a.book_id,
            book_b.book_id,
            resemblance,
            score if status in {"fully_supported", "partially_supported"} else None,
            status,
            dimensions_available=list(independent_used or shared),
            dimensions_expected=expected,
            coverage_fraction=frac,
            language_compatibility=lang_compat,
            reason=None
            if status in {"fully_supported", "partially_supported"}
            else "insufficient_language_independent_fingerprint_coverage",
        )

    if resemblance == "pacing":
        comps_a = list((book_a.meta or {}).get("pacing_components_used") or [])
        comps_b = list((book_b.meta or {}).get("pacing_components_used") or [])
        shared = sorted(set(comps_a) & set(comps_b))
        expected = sorted(LANGUAGE_INDEPENDENT_PACING_COMPONENTS)
        independent_used = [c for c in shared if c in LANGUAGE_INDEPENDENT_PACING_COMPONENTS]
        if book_a.pacing_arc is None or book_b.pacing_arc is None:
            return ComparisonValidity(
                book_a.book_id,
                book_b.book_id,
                resemblance,
                None,
                "unavailable",
                dimensions_expected=expected,
                language_compatibility=lang_compat,
                reason="missing_pacing_arc",
            )
        status = status_from_coverage(
            available=independent_used or shared,
            expected=expected,
            min_full=0.99,
            min_partial=0.4,
        )
        frac = coverage(independent_used or shared, expected)
        return ComparisonValidity(
            book_a.book_id,
            book_b.book_id,
            resemblance,
            score if status in {"fully_supported", "partially_supported"} else None,
            status,
            dimensions_available=list(independent_used or shared),
            dimensions_expected=expected,
            coverage_fraction=frac,
            language_compatibility=lang_compat,
            reason=None
            if status != "unsupported"
            else "pacing_dominated_by_missing_language_dependent_components",
        )

    if resemblance == "emotional_arc":
        if book_a.emotion_arc is None or book_b.emotion_arc is None:
            return ComparisonValidity(
                book_a.book_id,
                book_b.book_id,
                resemblance,
                None,
                "unavailable",
                language_compatibility=lang_compat,
                reason="missing_emotion_arc",
            )
        if lang_compat == "cross_language":
            return ComparisonValidity(
                book_a.book_id,
                book_b.book_id,
                resemblance,
                None,
                "unsupported",
                language_compatibility=lang_compat,
                reason="english_emotion_model_not_cross_lingual",
            )
        return ComparisonValidity(
            book_a.book_id,
            book_b.book_id,
            resemblance,
            score,
            "fully_supported",
            dimensions_available=["emotion_intensity"],
            dimensions_expected=["emotion_intensity"],
            coverage_fraction=1.0,
            language_compatibility=lang_compat,
        )

    # composite — validity is derived from contributing axes elsewhere
    return ComparisonValidity(
        book_a.book_id,
        book_b.book_id,
        resemblance,
        score,
        "fully_supported" if score == score else "unavailable",
        language_compatibility=lang_compat,
    )


def _similarity_matrix(
    books: Sequence[BookFeatures],
    attr: str,
    resemblance: ResemblanceType,
) -> pd.DataFrame:
    ids = [b.book_id for b in books]
    n = len(books)
    mat = np.eye(n, dtype=np.float64)
    vectors = []
    valid = []
    for b in books:
        vec = getattr(b, attr)
        if vec is None or (isinstance(vec, np.ndarray) and vec.size == 0):
            vectors.append(None)
            valid.append(False)
        else:
            # Resample arcs to fixed length for comparison.
            if attr in {"emotion_arc", "pacing_arc"}:
                vectors.append(_resample_series(np.asarray(vec, dtype=np.float64), 50))
            else:
                vectors.append(np.asarray(vec, dtype=np.float64).ravel())
            valid.append(True)

    for i in range(n):
        for j in range(i + 1, n):
            if not (valid[i] and valid[j]):
                score = float("nan")
                shared: list[str] = []
            else:
                shared = []
                if resemblance == "stylistic":
                    names_i = (books[i].meta or {}).get("fingerprint_dim_names") or []
                    names_j = (books[j].meta or {}).get("fingerprint_dim_names") or []
                    from book_analyzer.corpus.validity import shared_finite_dims

                    shared = shared_finite_dims(
                        names_i, vectors[i], names_j, vectors[j]
                    )
                if resemblance in {"emotional_arc", "pacing"}:
                    score = _arc_similarity(vectors[i], vectors[j])  # type: ignore[arg-type]
                elif resemblance == "topic":
                    score = _histogram_similarity(vectors[i], vectors[j])  # type: ignore[arg-type]
                else:
                    score = _cosine(vectors[i], vectors[j])  # type: ignore[arg-type]
                validity = _axis_pair_validity(
                    books[i],
                    books[j],
                    resemblance,
                    score=score,
                    shared_dims=shared,
                )
                if validity.status in {"unsupported", "unavailable"}:
                    score = float("nan")
            lw = books[i].length_weight(books[j])
            # Preserve NaN when either book lacks this axis so composite /
            # neighbor logic can average *available* axes only. Storing 0.0
            # here previously made missing axes look like total dissimilarity
            # and dragged composites toward zero.
            weighted = score * lw if score == score else float("nan")
            mat[i, j] = mat[j, i] = weighted

    return pd.DataFrame(mat, index=ids, columns=ids)


def _pairs_from_matrix(
    mat: pd.DataFrame,
    resemblance: ResemblanceType,
    books: Sequence[BookFeatures],
) -> list[dict[str, Any]]:
    by_id = {b.book_id: b for b in books}
    rows: list[dict[str, Any]] = []
    ids = list(mat.index)
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            ba, bb = by_id[a], by_id[b]
            weighted = float(mat.loc[a, b])
            lw = ba.length_weight(bb)
            raw = weighted / lw if (weighted == weighted and lw > 1e-12) else weighted

            shared: list[str] = []
            if resemblance == "stylistic":
                from book_analyzer.corpus.validity import shared_finite_dims

                shared = shared_finite_dims(
                    (ba.meta or {}).get("fingerprint_dim_names"),
                    ba.fingerprint,
                    (bb.meta or {}).get("fingerprint_dim_names"),
                    bb.fingerprint,
                )
            validity = _axis_pair_validity(
                ba,
                bb,
                resemblance,
                score=float(raw) if raw == raw else float("nan"),
                shared_dims=shared,
            )
            # Persist unsupported/unavailable rows with null scores so the UI
            # can distinguish "missing" from "low similarity".
            if validity.status in {"unsupported", "unavailable"}:
                row = PairComparison(
                    book_a=a,
                    book_b=b,
                    resemblance_type=resemblance,
                    score=float("nan"),
                    length_weight=lw,
                    weighted_score=float("nan"),
                    explanation=_explain(resemblance, float("nan"), lw),
                    details=validity.to_dict(),
                ).to_dict()
                row.update(
                    {
                        "status": validity.status,
                        "dimensions_available": validity.dimensions_available,
                        "dimensions_expected": validity.dimensions_expected,
                        "coverage_fraction": validity.coverage_fraction,
                        "models": json.dumps(validity.models, ensure_ascii=False)
                        if validity.models
                        else None,
                        "language_compatibility": validity.language_compatibility,
                        "validity_reason": validity.reason,
                    }
                )
                rows.append(row)
                continue
            if weighted != weighted:  # NaN without a validity row — skip
                continue
            row = PairComparison(
                book_a=a,
                book_b=b,
                resemblance_type=resemblance,
                score=float(raw) if raw == raw else float("nan"),
                length_weight=lw,
                weighted_score=weighted,
                explanation=_explain(resemblance, weighted, lw),
                details=validity.to_dict(),
            ).to_dict()
            row.update(
                {
                    "status": validity.status,
                    "dimensions_available": validity.dimensions_available,
                    "dimensions_expected": validity.dimensions_expected,
                    "coverage_fraction": validity.coverage_fraction,
                    "models": json.dumps(validity.models, ensure_ascii=False)
                    if validity.models
                    else None,
                    "language_compatibility": validity.language_compatibility,
                    "validity_reason": validity.reason,
                }
            )
            rows.append(row)
    return rows


def _explain(resemblance: ResemblanceType, score: float, lw: float) -> str:
    axis = {
        "semantic": "mean book embedding cosine similarity (not identical meaning)",
        "stylistic": "stylistic fingerprint vector similarity",
        "topic": "topic-histogram overlap",
        "emotional_arc": "resampled emotion trajectory similarity",
        "pacing": "resampled pacing trajectory similarity",
        "lexical": "lexical / function-word profile similarity",
        "composite": "mean of available resemblance axes",
    }[resemblance]
    return (
        f"Resemblance type: {resemblance}. Measured via {axis}. "
        f"Length weight={lw:.3f} applied because book lengths differ. "
        f"Weighted score={score:.3f}."
    )


def _composite_matrix(
    matrices: Mapping[str, pd.DataFrame],
    ids: Sequence[str],
) -> pd.DataFrame:
    n = len(ids)
    acc = np.zeros((n, n), dtype=np.float64)
    counts = np.zeros((n, n), dtype=np.float64)
    for name, mat in matrices.items():
        if name == "composite":
            continue
        arr = mat.reindex(index=list(ids), columns=list(ids)).to_numpy(dtype=np.float64)
        mask = ~np.isnan(arr)
        acc = np.where(mask, acc + np.nan_to_num(arr, nan=0.0), acc)
        counts = np.where(mask, counts + 1.0, counts)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.divide(acc, counts, out=np.zeros_like(acc), where=counts > 0)
    np.fill_diagonal(mean, 1.0)
    return pd.DataFrame(mean, index=list(ids), columns=list(ids))


def _cluster_books(
    similarity: pd.DataFrame,
    ids: Sequence[str],
    *,
    n_clusters: int | None,
) -> pd.DataFrame:
    n = len(ids)
    if n < 2 or not _SKLEARN:
        return pd.DataFrame({"book_id": list(ids), "cluster": [0] * n})
    # Convert similarity to distance. Treat missing (NaN) similarity as
    # maximal distance so agglomerative clustering still receives a finite matrix.
    sim = similarity.to_numpy(dtype=np.float64)
    sim = np.nan_to_num(sim, nan=0.0)
    dist = np.clip(1.0 - sim, 0.0, None)
    np.fill_diagonal(dist, 0.0)
    k = n_clusters or max(2, min(5, n // 2 or 1))
    k = max(1, min(k, n))
    try:
        model = AgglomerativeClustering(
            n_clusters=k,
            metric="precomputed",
            linkage="average",
        )
        labels = model.fit_predict(dist)
    except TypeError:
        # Older sklearn uses affinity=
        model = AgglomerativeClustering(
            n_clusters=k,
            affinity="precomputed",
            linkage="average",
        )
        labels = model.fit_predict(dist)
    return pd.DataFrame({"book_id": list(ids), "cluster": [int(x) for x in labels]})


def _nearest_neighbors(
    similarity: pd.DataFrame,
    ids: Sequence[str],
    *,
    top_k: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for a in ids:
        scores = (
            similarity.loc[a]
            .drop(labels=[a], errors="ignore")
            .dropna()
            .sort_values(ascending=False)
        )
        for rank, (b, score) in enumerate(scores.head(top_k).items(), start=1):
            rows.append(
                {
                    "book_id": a,
                    "neighbor_book_id": b,
                    "rank": rank,
                    "composite_similarity": float(score),
                    "resemblance_type": "composite",
                    "explanation": (
                        f"Nearest neighbor by composite resemblance "
                        f"(mean of available axes), score={float(score):.3f}."
                    ),
                }
            )
    return pd.DataFrame(rows)


def _corpus_outliers(
    similarity: pd.DataFrame,
    ids: Sequence[str],
    books: Sequence[BookFeatures],
    *,
    z_threshold: float,
) -> pd.DataFrame:
    # Mean similarity to others; low = outlier.
    means = []
    for a in ids:
        others = similarity.loc[a].drop(labels=[a], errors="ignore").dropna()
        means.append(float(others.mean()) if len(others) else 1.0)
    arr = np.asarray(means, dtype=np.float64)
    mu = float(arr.mean()) if arr.size else 0.0
    sd = float(arr.std()) if arr.size else 1.0
    sd = sd if sd > 1e-12 else 1.0
    rows = []
    by_id = {b.book_id: b for b in books}
    for book_id, m in zip(ids, means):
        z = (m - mu) / sd
        if z <= -z_threshold:
            rows.append(
                {
                    "book_id": book_id,
                    "mean_composite_similarity": m,
                    "z_score": float(z),
                    "n_words": by_id[book_id].n_words,
                    "kind": "corpus_outlier",
                    "explanation": (
                        "Low mean composite similarity to other books "
                        "(measurement, not a quality judgment)."
                    ),
                }
            )
    return pd.DataFrame(rows)


def _distinguishing_features(books: Sequence[BookFeatures]) -> pd.DataFrame:
    """Highlight per-book features that deviate from the corpus mean fingerprint."""
    rows: list[dict[str, Any]] = []
    fps = [(b.book_id, b.fingerprint) for b in books if b.fingerprint is not None]
    if len(fps) < 2:
        # Fall back to length extremes.
        if books:
            lengths = sorted(books, key=lambda b: b.n_words)
            rows.append(
                {
                    "book_id": lengths[0].book_id,
                    "feature": "n_words",
                    "value": lengths[0].n_words,
                    "z_score": None,
                    "explanation": "Shortest book by word count in this corpus sample.",
                }
            )
            if lengths[-1].book_id != lengths[0].book_id:
                rows.append(
                    {
                        "book_id": lengths[-1].book_id,
                        "feature": "n_words",
                        "value": lengths[-1].n_words,
                        "z_score": None,
                        "explanation": "Longest book by word count in this corpus sample.",
                    }
                )
        return pd.DataFrame(rows)

    # Align fingerprint dims by padding with NaN (not 0) so a book that
    # never reported a trailing dimension does not masquerade as "measured
    # zero" and pull the corpus mean toward it.
    dim = max(v.size for _, v in fps)
    mat = np.full((len(fps), dim), np.nan, dtype=np.float64)
    ids = []
    names_by_book = {b.book_id: b.meta.get("fingerprint_dim_names") for b in books}
    dim_names: list[str] | None = next(
        (names_by_book[bid] for bid, _ in fps if names_by_book.get(bid)), None
    )
    for i, (bid, vec) in enumerate(fps):
        ids.append(bid)
        v = np.asarray(vec, dtype=np.float64).ravel()
        mat[i, : v.size] = v
    with np.errstate(invalid="ignore"):
        mu = np.nanmean(mat, axis=0)
        sd = np.nanstd(mat, axis=0)
    sd = np.where(~np.isfinite(sd) | (sd < 1e-12), 1.0, sd)
    z = (mat - mu) / sd
    for i, bid in enumerate(ids):
        row_z = z[i]
        valid = np.isfinite(row_z)
        if not valid.any():
            continue
        j = int(np.nanargmax(np.where(valid, np.abs(row_z), -np.inf)))
        label = dim_names[j] if dim_names and j < len(dim_names) else str(j)
        rows.append(
            {
                "book_id": bid,
                "feature": f"fingerprint_dim_{label}",
                "value": float(mat[i, j]),
                "z_score": float(z[i, j]),
                "explanation": (
                    f"Fingerprint dimension '{label}' is the strongest deviation "
                    f"from the corpus mean (z={float(z[i, j]):.2f})."
                ),
            }
        )
    return pd.DataFrame(rows)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    """NaN-aware cosine similarity over the dims both vectors actually have.

    Padding a shorter/partial vector with zeros (the previous behavior)
    silently treats "unavailable" as "measured as absent", which drags
    similarity toward whatever the padded value implies. Instead, pad with
    ``NaN`` and compare only the dimensions where *both* vectors have a real
    (non-NaN) value — pairwise-complete, matching how the corpus-wide
    z-scored fingerprint vectors carry ``NaN`` for dimensions a book never
    reported.
    """
    n = max(a.size, b.size)
    aa = np.full(n, np.nan, dtype=np.float64)
    bb = np.full(n, np.nan, dtype=np.float64)
    aa[: a.size] = a
    bb[: b.size] = b
    mask = np.isfinite(aa) & np.isfinite(bb)
    if not mask.any():
        return float("nan")
    av = aa[mask]
    bv = bb[mask]
    na = np.linalg.norm(av)
    nb = np.linalg.norm(bv)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(av, bv) / (na * nb))


def _histogram_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Bhattacharyya coefficient on non-negative histograms."""
    n = max(a.size, b.size)
    aa = np.zeros(n)
    bb = np.zeros(n)
    aa[: a.size] = np.clip(a, 0, None)
    bb[: b.size] = np.clip(b, 0, None)
    if aa.sum() > 0:
        aa = aa / aa.sum()
    if bb.sum() > 0:
        bb = bb / bb.sum()
    return float(np.sum(np.sqrt(aa * bb)))


def _arc_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation mapped to [0, 1], plus cosine blend."""
    if a.size != b.size:
        m = min(a.size, b.size)
        a = a[:m]
        b = b[:m]
    if a.size < 2:
        return _cosine(a, b)
    a0 = a - a.mean()
    b0 = b - b.mean()
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    corr = float(np.dot(a0, b0) / denom) if denom > 1e-12 else 0.0
    corr01 = 0.5 * (corr + 1.0)
    cos = _cosine(a, b)
    return float(0.5 * corr01 + 0.5 * cos)


def _resample_series(arr: np.ndarray, length: int) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64).ravel()
    if arr.size == 0:
        return np.zeros(length)
    if arr.size == length:
        return arr
    x_old = np.linspace(0.0, 1.0, arr.size)
    x_new = np.linspace(0.0, 1.0, length)
    return np.interp(x_new, x_old, arr)


def _numeric_or_none(value: Any) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, Mapping):
        for key in ("value", "scaled_sqrt", "normalized", "original"):
            if key in value and value[key] not in (None, ""):
                return _numeric_or_none(value[key])
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if num != num:  # NaN
        return None
    return num


def _as_1d(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        # Stable order by key; unwrap MetadataValue / {value: ...} cells.
        keys = sorted(value.keys(), key=lambda k: str(k))
        nums = [_numeric_or_none(value[k]) for k in keys]
        nums = [n for n in nums if n is not None]
        if not nums:
            return None
        return np.asarray(nums, dtype=np.float64)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, np.ndarray)):
        nums: list[float] = []
        for item in value:
            if isinstance(item, Mapping):
                num = _numeric_or_none(
                    item.get("value")
                    if item.get("value") is not None
                    else item.get("scaled_sqrt")
                    if item.get("scaled_sqrt") is not None
                    else item.get("normalized")
                )
            else:
                num = _numeric_or_none(item)
            if num is not None:
                nums.append(num)
        if not nums:
            return None
        return np.asarray(nums, dtype=np.float64)
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.size == 0:
        return None
    return arr.ravel()
