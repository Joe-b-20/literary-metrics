"""Topic modeling with BERTopic or an sklearn embedding+clustering fallback.

Designed to survive short books/chapters: weak evidence yields outlier or
uncertain assignments rather than forced confident topics, and never crashes
the pipeline on sparse input.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

from book_analyzer.analysis._provenance import (
    package_versions,
    resolve_model_revision,
)

logger = logging.getLogger(__name__)

BackendName = Literal["bertopic", "sklearn", "none"]

_BERTOPIC_ERR: str | None = None
try:
    from bertopic import BERTopic  # type: ignore

    _HAS_BERTOPIC = True
except ImportError:
    BERTopic = None  # type: ignore[misc, assignment]
    _HAS_BERTOPIC = False
    _BERTOPIC_ERR = "BERTopic is not installed"

_SKLEARN_ERR: str | None = None
try:
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False
    _SKLEARN_ERR = "scikit-learn is not installed"


OUTLIER_TOPIC = -1
UNCERTAIN_TOPIC = -2


@dataclass
class TopicInfo:
    topic_id: int
    label: str
    terms: list[str]
    size: int
    representative_ids: list[str] = field(default_factory=list)
    confidence_mean: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "topic_id": self.topic_id,
            "label": self.label,
            "terms": self.terms,
            "size": self.size,
            "representative_ids": self.representative_ids,
            "confidence_mean": self.confidence_mean,
        }


@dataclass
class TopicModelResult:
    """Assignments and topic catalog for a book or corpus."""

    backend: BackendName
    available: bool
    reason: str | None
    topics: list[TopicInfo]
    assignments: pd.DataFrame  # id, topic_id, probability, chapter_id?, status
    prevalence_by_chapter: pd.DataFrame
    dynamics: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    embedding_model_name: str | None = None
    embedding_model_revision: str | None = None
    package_versions: dict[str, str | None] = field(default_factory=dict)

    def to_meta(self) -> dict[str, Any]:
        if not self.available:
            status = "unavailable"
        elif self.meta.get("weak_evidence") or self.meta.get("short_input"):
            # Fitted, but evidence was too weak for confident topics (short
            # book/chapter, empty vocabulary, single weak cluster, ...).
            status = "partial"
        else:
            status = "ok"
        return {
            "backend": self.backend,
            "backend_package_version": self.package_versions.get(self.backend),
            "embedding_model_name": self.embedding_model_name,
            "embedding_model_revision": self.embedding_model_revision,
            "package_versions": self.package_versions,
            "available": self.available,
            "reason": self.reason,
            "status": status,
            "n_topics": len([t for t in self.topics if t.topic_id >= 0]),
            "n_assignments": len(self.assignments),
            **self.meta,
        }


@dataclass
class TopicConfigLike:
    """Duck-typed subset of AppConfig.topics used by the modeler."""

    min_topic_size: int = 10
    n_topics: int | None = None
    min_documents: int = 20
    short_book_threshold_sentences: int = 40
    short_chapter_threshold_sentences: int = 5
    outlier_probability_threshold: float = 0.3
    calculate_probabilities: bool = True
    top_n_words: int = 10


class TopicModeler:
    """Fit book- or corpus-level topics with graceful degradation."""

    def __init__(
        self,
        *,
        backend: Literal["bertopic", "sklearn", "auto"] = "auto",
        embedding_model_name: str | None = None,
        config: TopicConfigLike | Any | None = None,
        random_state: int = 42,
    ) -> None:
        self.embedding_model_name = embedding_model_name
        self.embedding_model_revision = (
            resolve_model_revision(embedding_model_name) if embedding_model_name else None
        )
        self.package_versions = {
            "bertopic": package_versions(["bertopic"])["bertopic"],
            "sklearn": package_versions(["scikit-learn"])["scikit-learn"],
        }
        self.config = _coerce_config(config)
        self.random_state = random_state
        self.backend: BackendName
        self.available: bool
        self.reason: str | None

        if backend == "bertopic":
            if _HAS_BERTOPIC:
                self.backend, self.available, self.reason = "bertopic", True, None
            else:
                self.backend, self.available, self.reason = "none", False, _BERTOPIC_ERR
        elif backend == "sklearn":
            if _HAS_SKLEARN:
                self.backend, self.available, self.reason = "sklearn", True, None
            else:
                self.backend, self.available, self.reason = "none", False, _SKLEARN_ERR
        else:  # auto
            if _HAS_BERTOPIC:
                self.backend, self.available, self.reason = "bertopic", True, None
            elif _HAS_SKLEARN:
                self.backend, self.available, self.reason = "sklearn", True, None
                self.reason = f"BERTopic unavailable ({_BERTOPIC_ERR}); using sklearn fallback"
            else:
                self.backend, self.available, self.reason = (
                    "none",
                    False,
                    f"No topic backend available ({_BERTOPIC_ERR}; {_SKLEARN_ERR})",
                )

        self._model: Any = None

    def _provenance_kwargs(self) -> dict[str, Any]:
        return {
            "embedding_model_name": self.embedding_model_name,
            "embedding_model_revision": self.embedding_model_revision,
            "package_versions": self.package_versions,
        }

    # ------------------------------------------------------------------ fit --

    def fit_transform(
        self,
        texts: Sequence[str],
        *,
        ids: Sequence[str],
        chapter_ids: Sequence[str | None] | None = None,
        embeddings: np.ndarray | None = None,
        scope: Literal["book", "corpus"] = "book",
    ) -> TopicModelResult:
        """Fit topics and assign documents. Never raises on short input."""
        docs = [t if isinstance(t, str) else str(t or "") for t in texts]
        id_list = list(ids)
        n = len(docs)
        if len(id_list) != n:
            raise ValueError("ids length must match texts")

        ch_ids: list[str | None]
        if chapter_ids is None:
            ch_ids = [None] * n
        else:
            ch_ids = list(chapter_ids)
            if len(ch_ids) != n:
                raise ValueError("chapter_ids length must match texts")

        empty = self._empty_result(
            id_list,
            ch_ids,
            reason=self.reason,
            note="no documents" if n == 0 else None,
        )
        if n == 0:
            return empty

        if not self.available:
            return self._all_uncertain(id_list, ch_ids, reason=self.reason or "unavailable")

        # Short-document guard: do not force topics.
        if n < self.config.min_documents or n < self.config.short_book_threshold_sentences:
            return self._all_uncertain(
                id_list,
                ch_ids,
                reason=(
                    f"too few documents for reliable topics "
                    f"(n={n}, min={self.config.min_documents})"
                ),
                meta={"short_input": True, "scope": scope},
            )

        try:
            if self.backend == "bertopic":
                return self._fit_bertopic(docs, id_list, ch_ids, embeddings, scope)
            if self.backend == "sklearn":
                return self._fit_sklearn(docs, id_list, ch_ids, embeddings, scope)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Topic modeling failed; marking uncertain")
            return self._all_uncertain(
                id_list,
                ch_ids,
                reason=f"topic modeling failed: {exc}",
                meta={"scope": scope},
            )

        return self._all_uncertain(id_list, ch_ids, reason="no backend executed")

    def fit_book(
        self,
        sentences: Sequence[Mapping[str, Any]] | pd.DataFrame,
        *,
        embeddings: np.ndarray | None = None,
        text_key: str = "text",
        id_key: str = "sentence_id",
        chapter_key: str = "chapter_id",
    ) -> TopicModelResult:
        texts, ids, chapters = _frame_or_records(sentences, text_key, id_key, chapter_key)
        return self.fit_transform(
            texts, ids=ids, chapter_ids=chapters, embeddings=embeddings, scope="book"
        )

    def fit_corpus(
        self,
        documents: Sequence[Mapping[str, Any]] | pd.DataFrame,
        *,
        embeddings: np.ndarray | None = None,
        text_key: str = "text",
        id_key: str = "id",
        chapter_key: str = "chapter_id",
    ) -> TopicModelResult:
        texts, ids, chapters = _frame_or_records(documents, text_key, id_key, chapter_key)
        return self.fit_transform(
            texts, ids=ids, chapter_ids=chapters, embeddings=embeddings, scope="corpus"
        )

    # ----------------------------------------------------------- backends --

    def _fit_bertopic(
        self,
        docs: list[str],
        ids: list[str],
        chapter_ids: list[str | None],
        embeddings: np.ndarray | None,
        scope: str,
    ) -> TopicModelResult:
        min_size = max(2, min(self.config.min_topic_size, max(2, len(docs) // 5)))
        kwargs: dict[str, Any] = {
            "min_topic_size": min_size,
            "calculate_probabilities": self.config.calculate_probabilities,
            "nr_topics": self.config.n_topics,
            "verbose": False,
        }
        # Avoid umap/hdbscan crash on tiny corpora by letting BERTopic defaults
        # run inside try; we already gated on min_documents.
        model = BERTopic(**{k: v for k, v in kwargs.items() if v is not None})
        emb = np.asarray(embeddings) if embeddings is not None else None
        if emb is not None:
            if emb.ndim != 2 or emb.shape[0] != len(docs):
                logger.warning("Ignoring embeddings with mismatched shape for BERTopic")
                emb = None
            elif not np.isfinite(emb).all():
                logger.warning("Non-finite BERTopic embeddings sanitized to 0")
                emb = np.nan_to_num(
                    np.asarray(emb, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
                )

        topics, probs = model.fit_transform(docs, embeddings=emb)
        self._model = model

        topic_info = self._topics_from_bertopic(model, ids, topics)
        assignments = self._assignments_frame(
            ids, chapter_ids, list(topics), probs if probs is not None else None
        )
        prevalence = prevalence_by_chapter(assignments)
        dynamics = topic_dynamics(assignments)
        return TopicModelResult(
            backend="bertopic",
            available=True,
            reason=None,
            topics=topic_info,
            assignments=assignments,
            prevalence_by_chapter=prevalence,
            dynamics=dynamics,
            meta={"scope": scope, "min_topic_size": min_size},
            **self._provenance_kwargs(),
        )

    def _fit_sklearn(
        self,
        docs: list[str],
        ids: list[str],
        chapter_ids: list[str | None],
        embeddings: np.ndarray | None,
        scope: str,
    ) -> TopicModelResult:
        n = len(docs)
        # Determine cluster count conservatively.
        if self.config.n_topics:
            k = max(1, min(self.config.n_topics, n // max(2, self.config.min_topic_size)))
        else:
            k = max(1, min(8, n // max(self.config.min_topic_size, 5)))
        k = max(1, min(k, max(1, n - 1)))

        emb_in = np.asarray(embeddings) if embeddings is not None else None
        if emb_in is not None and emb_in.ndim == 2 and emb_in.shape[0] == n:
            X = np.asarray(emb_in, dtype=np.float64)
            if not np.isfinite(X).all():
                logger.warning("Non-finite embedding values replaced with 0 for sklearn topics")
                X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
            # Reduce dim for clustering stability when high-dimensional.
            if X.shape[1] > 50 and n > 10:
                n_comp = min(50, X.shape[1] - 1, n - 1)
                if n_comp >= 2:
                    X = TruncatedSVD(n_components=n_comp, random_state=self.random_state).fit_transform(X)
        else:
            # Prefer documents with some content; all-empty corpus → uncertain.
            if not any(d.strip() for d in docs):
                return self._all_uncertain(
                    ids,
                    chapter_ids,
                    reason="all documents empty; marking uncertain",
                    meta={"scope": scope},
                )
            vectorizer = TfidfVectorizer(
                max_features=5000,
                stop_words="english",
                min_df=1,
                max_df=0.95 if n >= 5 else 1.0,
            )
            try:
                X = vectorizer.fit_transform(docs).toarray()
            except ValueError:
                return self._all_uncertain(
                    ids,
                    chapter_ids,
                    reason="TF-IDF vocabulary empty; marking uncertain",
                    meta={"scope": scope},
                )

        if X.size == 0 or X.shape[0] < 2:
            return self._all_uncertain(
                ids,
                chapter_ids,
                reason="insufficient feature matrix for sklearn topics",
                meta={"scope": scope},
            )

        if k == 1 or n < self.config.min_topic_size * 2:
            # Single weak cluster → treat as uncertain rather than confident topic.
            return self._all_uncertain(
                ids,
                chapter_ids,
                reason="insufficient separation for sklearn topics",
                meta={"scope": scope, "k": k},
            )

        clustering = AgglomerativeClustering(n_clusters=k)
        labels = clustering.fit_predict(X)

        # Term labels via per-cluster TF-IDF centroid keywords.
        term_map = _cluster_terms(docs, labels, top_n=self.config.top_n_words)

        # Soft confidence: inverse distance to own centroid, normalized.
        probs = _cluster_confidence(X, labels)
        topic_ids = [int(lbl) for lbl in labels]
        # Mark low-confidence docs as outliers.
        thr = self.config.outlier_probability_threshold
        final_topics: list[int] = []
        for t, p in zip(topic_ids, probs):
            if p < thr:
                final_topics.append(OUTLIER_TOPIC)
            else:
                final_topics.append(t)

        topic_info: list[TopicInfo] = []
        counts = Counter(final_topics)
        for tid in sorted(set(final_topics)):
            if tid < 0:
                continue
            members = [ids[i] for i, t in enumerate(final_topics) if t == tid]
            topic_info.append(
                TopicInfo(
                    topic_id=tid,
                    label=" / ".join(term_map.get(tid, [f"topic_{tid}"])[:5]),
                    terms=term_map.get(tid, []),
                    size=counts[tid],
                    representative_ids=members[:5],
                    confidence_mean=float(
                        np.mean([probs[i] for i, t in enumerate(final_topics) if t == tid])
                    )
                    if members
                    else None,
                )
            )

        assignments = self._assignments_frame(ids, chapter_ids, final_topics, probs)
        prevalence = prevalence_by_chapter(assignments)
        dynamics = topic_dynamics(assignments)
        self._model = {"k": k, "labels": final_topics}
        return TopicModelResult(
            backend="sklearn",
            available=True,
            reason=self.reason,
            topics=topic_info,
            assignments=assignments,
            prevalence_by_chapter=prevalence,
            dynamics=dynamics,
            meta={"scope": scope, "k": k},
            **self._provenance_kwargs(),
        )

    # ----------------------------------------------------------- helpers --

    def _topics_from_bertopic(
        self,
        model: Any,
        ids: list[str],
        topics: Sequence[int],
    ) -> list[TopicInfo]:
        info: list[TopicInfo] = []
        counts = Counter(int(t) for t in topics)
        topic_model_info = model.get_topic_info()
        for _, row in topic_model_info.iterrows():
            tid = int(row["Topic"])
            if tid < 0:
                continue
            words = model.get_topic(tid) or []
            terms = [w for w, _ in words[: self.config.top_n_words]]
            members = [ids[i] for i, t in enumerate(topics) if int(t) == tid]
            name = str(row.get("Name") or " / ".join(terms[:5]) or f"topic_{tid}")
            info.append(
                TopicInfo(
                    topic_id=tid,
                    label=name,
                    terms=terms,
                    size=int(counts.get(tid, row.get("Count", 0))),
                    representative_ids=members[:5],
                )
            )
        return info

    def _assignments_frame(
        self,
        ids: list[str],
        chapter_ids: list[str | None],
        topics: Sequence[int],
        probs: Any,
    ) -> pd.DataFrame:
        rows = []
        prob_arr: np.ndarray | None
        if probs is None:
            prob_arr = None
        else:
            prob_arr = np.asarray(probs)
        for i, (doc_id, ch, tid) in enumerate(zip(ids, chapter_ids, topics)):
            if prob_arr is None:
                probability = None
            elif prob_arr.ndim == 1:
                probability = float(prob_arr[i])
            elif tid >= 0 and tid < prob_arr.shape[1]:
                probability = float(prob_arr[i, tid])
            else:
                probability = float(np.max(prob_arr[i])) if prob_arr.size else None

            status = "assigned"
            topic_id = int(tid)
            if topic_id == OUTLIER_TOPIC:
                status = "outlier"
            elif topic_id == UNCERTAIN_TOPIC:
                status = "uncertain"
            elif (
                probability is not None
                and probability < self.config.outlier_probability_threshold
            ):
                status = "weak_evidence"
                topic_id = OUTLIER_TOPIC

            rows.append(
                {
                    "id": doc_id,
                    "chapter_id": ch,
                    "topic_id": topic_id,
                    "probability": probability,
                    "status": status,
                }
            )
        return pd.DataFrame(rows)

    def _all_uncertain(
        self,
        ids: list[str],
        chapter_ids: list[str | None],
        *,
        reason: str,
        meta: dict[str, Any] | None = None,
    ) -> TopicModelResult:
        assignments = pd.DataFrame(
            {
                "id": ids,
                "chapter_id": chapter_ids,
                "topic_id": [UNCERTAIN_TOPIC] * len(ids),
                "probability": [None] * len(ids),
                "status": ["uncertain"] * len(ids),
            }
        )
        return TopicModelResult(
            backend=self.backend,
            available=self.available,
            reason=reason,
            topics=[],
            assignments=assignments,
            prevalence_by_chapter=prevalence_by_chapter(assignments),
            dynamics=topic_dynamics(assignments),
            meta={"weak_evidence": True, **(meta or {})},
            **self._provenance_kwargs(),
        )

    def _empty_result(
        self,
        ids: list[str],
        chapter_ids: list[str | None],
        *,
        reason: str | None,
        note: str | None = None,
    ) -> TopicModelResult:
        assignments = pd.DataFrame(
            columns=["id", "chapter_id", "topic_id", "probability", "status"]
        )
        return TopicModelResult(
            backend=self.backend,
            available=self.available,
            reason=reason or note,
            topics=[],
            assignments=assignments,
            prevalence_by_chapter=pd.DataFrame(),
            dynamics={},
            meta={"empty": True},
            **self._provenance_kwargs(),
        )


# =================================================================== API ===


def prevalence_by_chapter(assignments: pd.DataFrame) -> pd.DataFrame:
    """Topic prevalence counts and shares per chapter."""
    if assignments is None or assignments.empty:
        return pd.DataFrame(
            columns=["chapter_id", "topic_id", "count", "share", "status_mode"]
        )
    df = assignments.copy()
    if "chapter_id" not in df.columns:
        df["chapter_id"] = None
    grouped = (
        df.groupby(["chapter_id", "topic_id"], dropna=False)
        .size()
        .reset_index(name="count")
    )
    # Shares are over real topics only (topic_id >= 0); outlier/uncertain rows
    # keep counts but get NaN share so they do not dilute topic mass.
    grouped["share"] = np.nan
    for _, g in grouped.groupby("chapter_id", dropna=False):
        real = g["topic_id"].astype(int) >= 0
        denom = float(g.loc[real, "count"].sum())
        if denom > 0 and bool(real.any()):
            grouped.loc[g.loc[real].index, "share"] = (
                g.loc[real, "count"].astype(float) / denom
            )
    return grouped.sort_values(["chapter_id", "topic_id"]).reset_index(drop=True)


def topic_dynamics(assignments: pd.DataFrame) -> dict[str, Any]:
    """Emergence, disappearance, and recurrence of topics across chapter order.

    Chapters are ordered by first appearance of their id in *assignments*.
    Short or single-chapter books return empty dynamics without error.
    """
    if assignments is None or assignments.empty:
        return {
            "emergence": [],
            "disappearance": [],
            "recurrence": [],
            "transitions": [],
            "note": "no assignments",
        }

    df = assignments.copy()
    if "chapter_id" not in df.columns or df["chapter_id"].isna().all():
        return {
            "emergence": [],
            "disappearance": [],
            "recurrence": [],
            "transitions": [],
            "note": "no chapter dimension",
        }

    # Preserve encounter order of chapters.
    chapter_order: list[str] = []
    for ch in df["chapter_id"]:
        if ch is None or (isinstance(ch, float) and np.isnan(ch)):
            continue
        chs = str(ch)
        if chs not in chapter_order:
            chapter_order.append(chs)
    if len(chapter_order) < 2:
        return {
            "emergence": [],
            "disappearance": [],
            "recurrence": [],
            "transitions": [],
            "note": "fewer than 2 chapters",
        }

    present: dict[str, set[int]] = {}
    for ch in chapter_order:
        subset = df[df["chapter_id"].astype(str) == ch]
        present[ch] = {
            int(t)
            for t in subset["topic_id"].tolist()
            if int(t) >= 0
        }

    emergence: list[dict[str, Any]] = []
    disappearance: list[dict[str, Any]] = []
    recurrence: list[dict[str, Any]] = []
    transitions: list[dict[str, Any]] = []
    seen_before: set[int] = set()
    last_seen: dict[int, str] = {}

    for i, ch in enumerate(chapter_order):
        cur = present[ch]
        if i > 0:
            prev = present[chapter_order[i - 1]]
            for t in cur - prev:
                if t not in seen_before:
                    emergence.append({"topic_id": t, "chapter_id": ch, "kind": "emergence"})
                else:
                    recurrence.append(
                        {
                            "topic_id": t,
                            "chapter_id": ch,
                            "previous_chapter_id": last_seen.get(t),
                            "kind": "recurrence",
                        }
                    )
            for t in prev - cur:
                disappearance.append(
                    {
                        "topic_id": t,
                        "chapter_id": chapter_order[i - 1],
                        "next_chapter_id": ch,
                        "kind": "disappearance",
                    }
                )
            # Dominant topic transition (by count).
            prev_dom = _dominant_topic(df, chapter_order[i - 1])
            cur_dom = _dominant_topic(df, ch)
            if prev_dom is not None and cur_dom is not None and prev_dom != cur_dom:
                transitions.append(
                    {
                        "from_topic": prev_dom,
                        "to_topic": cur_dom,
                        "from_chapter": chapter_order[i - 1],
                        "to_chapter": ch,
                    }
                )
        for t in cur:
            seen_before.add(t)
            last_seen[t] = ch

    return {
        "emergence": emergence,
        "disappearance": disappearance,
        "recurrence": recurrence,
        "transitions": transitions,
        "chapter_order": chapter_order,
        "kind": "measurement",
    }


def availability() -> dict[str, Any]:
    return {
        "bertopic": _HAS_BERTOPIC,
        "sklearn": _HAS_SKLEARN,
        "bertopic_reason": _BERTOPIC_ERR,
        "sklearn_reason": _SKLEARN_ERR,
    }


def _dominant_topic(df: pd.DataFrame, chapter_id: str) -> int | None:
    subset = df[df["chapter_id"].astype(str) == chapter_id]
    subset = subset[subset["topic_id"] >= 0]
    if subset.empty:
        return None
    counts = subset["topic_id"].value_counts()
    return int(counts.index[0])


def _cluster_terms(
    docs: list[str],
    labels: Sequence[int],
    *,
    top_n: int = 10,
) -> dict[int, list[str]]:
    if not _HAS_SKLEARN:
        return {}
    result: dict[int, list[str]] = {}
    label_arr = np.asarray(labels)
    for tid in sorted(set(int(x) for x in label_arr)):
        member_docs = [docs[i] for i, lab in enumerate(label_arr) if int(lab) == tid]
        if not member_docs:
            result[tid] = []
            continue
        try:
            vec = CountVectorizer(max_features=200, stop_words="english", min_df=1)
            X = vec.fit_transform(member_docs)
            scores = np.asarray(X.sum(axis=0)).ravel()
            vocab = np.array(vec.get_feature_names_out())
            order = np.argsort(-scores)[:top_n]
            result[tid] = [str(vocab[j]) for j in order]
        except ValueError:
            result[tid] = []
    return result


def _cluster_confidence(X: np.ndarray, labels: Sequence[int]) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    label_arr = np.asarray(labels)
    centroids: dict[int, np.ndarray] = {}
    for tid in set(int(x) for x in label_arr):
        members = arr[label_arr == tid]
        if members.size == 0:
            continue
        centroids[tid] = members.mean(axis=0)
    dists = np.zeros(len(arr), dtype=np.float64)
    for i in range(len(arr)):
        tid = int(label_arr[i])
        if tid not in centroids:
            dists[i] = 0.0
            continue
        dists[i] = float(np.linalg.norm(arr[i] - centroids[tid]))
    # Convert distance to [0,1] confidence via rank within cluster.
    conf = np.zeros(len(arr), dtype=np.float64)
    for tid in set(int(x) for x in label_arr):
        mask = label_arr == tid
        d = dists[mask]
        if d.size == 0:
            continue
        d_max = float(np.max(d))
        if d_max < 1e-12:
            conf[mask] = 1.0
        else:
            conf[mask] = 1.0 - (d / d_max)
    return conf


def _coerce_config(config: Any | None) -> TopicConfigLike:
    if config is None:
        return TopicConfigLike()
    if isinstance(config, TopicConfigLike):
        return config
    # AppConfig.topics or similar
    return TopicConfigLike(
        min_topic_size=int(getattr(config, "min_topic_size", 10)),
        n_topics=getattr(config, "n_topics", None),
        min_documents=int(getattr(config, "min_documents", 20)),
        short_book_threshold_sentences=int(
            getattr(config, "short_book_threshold_sentences", 40)
        ),
        short_chapter_threshold_sentences=int(
            getattr(config, "short_chapter_threshold_sentences", 5)
        ),
        outlier_probability_threshold=float(
            getattr(config, "outlier_probability_threshold", 0.3)
        ),
        calculate_probabilities=bool(getattr(config, "calculate_probabilities", True)),
        top_n_words=int(getattr(config, "top_n_words", 10)),
    )


def _frame_or_records(
    data: Sequence[Mapping[str, Any]] | pd.DataFrame,
    text_key: str,
    id_key: str,
    chapter_key: str,
) -> tuple[list[str], list[str], list[str | None]]:
    if isinstance(data, pd.DataFrame):
        texts = [str(x or "") for x in data[text_key].tolist()] if text_key in data.columns else []
        if id_key in data.columns:
            ids = [str(x) for x in data[id_key].tolist()]
        else:
            ids = [f"doc_{i:06d}" for i in range(len(texts))]
        if chapter_key in data.columns:
            chapters = [None if pd.isna(x) else str(x) for x in data[chapter_key].tolist()]
        else:
            chapters = [None] * len(texts)
        return texts, ids, chapters

    texts, ids, chapters = [], [], []
    for i, row in enumerate(data):
        texts.append(str(row.get(text_key, "") or ""))
        ids.append(str(row.get(id_key) or row.get("id") or f"doc_{i:06d}"))
        ch = row.get(chapter_key)
        chapters.append(None if ch is None else str(ch))
    return texts, ids, chapters
