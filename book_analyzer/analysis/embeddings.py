"""Semantic embeddings for sentences, paragraphs, chapters, and books.

Uses ``sentence-transformers`` when available (default model:
``all-MiniLM-L6-v2``). When the library or model cannot be loaded, the
embedder marks itself unavailable and callers receive structured status
rather than crashes.

**Interpretation note:** Embedding proximity indicates *vector similarity*,
not identical meaning. Helpers never claim two passages mean the same thing
solely because they are close in embedding space.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from book_analyzer.analysis._provenance import (
    package_versions,
    resolve_model_revision,
)
from book_analyzer.persistence.io import write_npy, write_parquet
from book_analyzer.pipeline.device import DeviceInfo, resolve_device

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
Level = Literal["sentence", "paragraph", "chapter", "book"]

_UNAVAILABLE_REASON: str | None = None
try:
    from sentence_transformers import SentenceTransformer  # type: ignore

    _HAS_ST = True
except ImportError:
    SentenceTransformer = None  # type: ignore[misc, assignment]
    _HAS_ST = False
    _UNAVAILABLE_REASON = "sentence-transformers is not installed"


@dataclass
class EmbeddingResult:
    """Embeddings plus row→id index and provenance."""

    level: Level
    embeddings: np.ndarray
    ids: list[str]
    model_name: str
    device: str
    available: bool = True
    reason: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    model_revision: str | None = None
    package_versions: dict[str, str | None] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.embeddings.shape[0]) if self.embeddings is not None else 0

    @property
    def dim(self) -> int:
        if self.embeddings is None or self.embeddings.ndim < 2:
            return 0
        return int(self.embeddings.shape[1])

    def index_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "row": list(range(len(self.ids))),
                "id": self.ids,
                "level": self.level,
            }
        )

    def to_meta(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "n": self.n,
            "dim": self.dim,
            "model_name": self.model_name,
            "model_revision": self.model_revision,
            "device": self.device,
            "package_versions": self.package_versions,
            "available": self.available,
            "reason": self.reason,
            "interpretation": (
                "Vector proximity measures embedding similarity only; "
                "it does not establish identical meaning."
            ),
            **self.meta,
        }


class EmbeddingEngine:
    """Batch embedding engine with CUDA/CPU fallback."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        *,
        device: str | DeviceInfo | None = None,
        batch_size: int | None = None,
        normalize: bool = True,
    ) -> None:
        self.model_name = model_name
        self.normalize = normalize
        self._model: Any = None
        self.available = False
        self.reason: str | None = None
        # Resolved once from the local HF cache (never the network); cheap
        # enough to always compute so every persisted result carries it.
        self.model_revision = resolve_model_revision(model_name)
        self.package_versions = package_versions(["sentence-transformers", "torch"])

        if isinstance(device, DeviceInfo):
            self.device_info = device
        elif device is None:
            self.device_info = resolve_device("auto")
        else:
            self.device_info = resolve_device(str(device))

        self.batch_size = batch_size or self.device_info.embedding_batch_size
        self.max_seq_length: int | None = None
        self._init_model()

    def _init_model(self) -> None:
        if not _HAS_ST:
            self.available = False
            self.reason = _UNAVAILABLE_REASON
            logger.warning("Embeddings unavailable: %s", self.reason)
            return
        try:
            device_str = self.device_info.sentence_transformers_device
            self._model = SentenceTransformer(self.model_name, device=device_str)
            self.max_seq_length = getattr(self._model, "max_seq_length", None)
            self.available = True
            self.reason = None
            logger.info(
                "Loaded embedding model %s on %s (batch_size=%d)",
                self.model_name,
                device_str,
                self.batch_size,
            )
        except Exception as exc:  # noqa: BLE001
            # Retry on CPU if GPU load failed.
            if self.device_info.device != "cpu":
                logger.warning(
                    "Embedding model failed on %s (%s); retrying on CPU",
                    self.device_info.device,
                    exc,
                )
                try:
                    self._model = SentenceTransformer(self.model_name, device="cpu")
                    self.device_info = resolve_device("cpu", embedding_batch_size=self.batch_size)
                    self.available = True
                    self.reason = f"fell back to CPU after: {exc}"
                    return
                except Exception as exc2:  # noqa: BLE001
                    exc = exc2
            self.available = False
            self.reason = f"failed to load embedding model: {exc}"
            self._model = None
            logger.error("Embeddings unavailable: %s", self.reason)

    # ---------------------------------------------------------------- encode --

    def encode(
        self,
        texts: Sequence[str],
        *,
        ids: Sequence[str] | None = None,
        level: Level = "sentence",
        batch_size: int | None = None,
        show_progress: bool = False,
    ) -> EmbeddingResult:
        """Embed a sequence of texts; empty input returns a zero-row result."""
        clean_texts = [t if isinstance(t, str) else str(t or "") for t in texts]
        n = len(clean_texts)
        id_list = list(ids) if ids is not None else [f"{level}_{i:06d}" for i in range(n)]
        if len(id_list) != n:
            raise ValueError("ids length must match texts length")

        if not self.available or self._model is None:
            dim = 384  # MiniLM default width for schema stability
            return EmbeddingResult(
                level=level,
                embeddings=np.zeros((n, dim), dtype=np.float32),
                ids=id_list,
                model_name=self.model_name,
                device=self.device_info.device,
                available=False,
                reason=self.reason or "embedder unavailable",
                meta={"placeholder": True},
                model_revision=self.model_revision,
                package_versions=self.package_versions,
            )

        if n == 0:
            dim = int(self._model.get_sentence_embedding_dimension())
            return EmbeddingResult(
                level=level,
                embeddings=np.zeros((0, dim), dtype=np.float32),
                ids=[],
                model_name=self.model_name,
                device=self.device_info.device,
                available=True,
                model_revision=self.model_revision,
                package_versions=self.package_versions,
            )

        bs = batch_size or self.batch_size
        try:
            vectors = self._model.encode(
                clean_texts,
                batch_size=bs,
                show_progress_bar=show_progress,
                convert_to_numpy=True,
                normalize_embeddings=self.normalize,
            )
            arr = np.asarray(vectors, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            return EmbeddingResult(
                level=level,
                embeddings=arr,
                ids=id_list,
                model_name=self.model_name,
                device=self.device_info.device,
                available=True,
                meta={
                    "batch_size": bs,
                    "normalized": self.normalize,
                    "max_seq_length": self.max_seq_length,
                    "truncation": (
                        "sentence-transformers truncates each input to "
                        "max_seq_length tokens; no additional chunking is applied"
                    ),
                },
                model_revision=self.model_revision,
                package_versions=self.package_versions,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("Embedding encode failed: %s", exc)
            dim = 384
            try:
                dim = int(self._model.get_sentence_embedding_dimension())
            except Exception:  # noqa: BLE001
                pass
            return EmbeddingResult(
                level=level,
                embeddings=np.zeros((n, dim), dtype=np.float32),
                ids=id_list,
                model_name=self.model_name,
                device=self.device_info.device,
                available=False,
                reason=f"encode failed: {exc}",
                meta={"placeholder": True},
                model_revision=self.model_revision,
                package_versions=self.package_versions,
            )

    def embed_sentences(
        self,
        sentences: Sequence[Mapping[str, Any]] | Sequence[str],
        *,
        text_key: str = "text",
        id_key: str = "sentence_id",
    ) -> EmbeddingResult:
        texts, ids = _extract_texts_ids(sentences, text_key, id_key, "sentence")
        return self.encode(texts, ids=ids, level="sentence")

    def embed_paragraphs(
        self,
        paragraphs: Sequence[Mapping[str, Any]] | Sequence[str],
        *,
        text_key: str = "text",
        id_key: str = "paragraph_id",
    ) -> EmbeddingResult:
        texts, ids = _extract_texts_ids(paragraphs, text_key, id_key, "paragraph")
        return self.encode(texts, ids=ids, level="paragraph")

    def embed_chapters(
        self,
        chapters: Sequence[Mapping[str, Any]] | Sequence[str],
        *,
        text_key: str = "text",
        id_key: str = "chapter_id",
    ) -> EmbeddingResult:
        texts, ids = _extract_texts_ids(chapters, text_key, id_key, "chapter")
        return self.encode(texts, ids=ids, level="chapter")

    def embed_book(
        self,
        text: str | Sequence[str],
        *,
        book_id: str,
        max_chars: int = 100_000,
    ) -> EmbeddingResult:
        """Embed a whole book by pooling chunk embeddings (mean)."""
        if isinstance(text, str):
            chunks = _chunk_text(text, max_chars=max_chars)
        else:
            chunks = [t for t in text if t]
        if not chunks:
            # One book id with empty text — never pass mismatched ids/texts to encode.
            return self.encode([""], ids=[book_id], level="book")
        chunk_result = self.encode(
            chunks,
            ids=[f"{book_id}__chunk_{i:04d}" for i in range(len(chunks))],
            level="sentence",
        )
        if chunk_result.n == 0:
            return EmbeddingResult(
                level="book",
                embeddings=np.zeros((0, chunk_result.dim), dtype=np.float32),
                ids=[],
                model_name=self.model_name,
                device=self.device_info.device,
                available=chunk_result.available,
                reason=chunk_result.reason,
                model_revision=self.model_revision,
                package_versions=self.package_versions,
            )
        pooled = chunk_result.embeddings.mean(axis=0, keepdims=True)
        if self.normalize:
            pooled = _l2_normalize(pooled)
        return EmbeddingResult(
            level="book",
            embeddings=pooled.astype(np.float32),
            ids=[book_id],
            model_name=self.model_name,
            device=self.device_info.device,
            available=chunk_result.available,
            reason=chunk_result.reason,
            meta={"n_chunks": len(chunks), "pooled": "mean", "chunk_max_chars": max_chars},
            model_revision=self.model_revision,
            package_versions=self.package_versions,
        )

    # ---------------------------------------------------------------- persist --

    def save_result(
        self,
        result: EmbeddingResult,
        embeddings_dir: Path | str,
        *,
        index_path: Path | str | None = None,
        extra_index_columns: Mapping[str, Sequence[Any]] | None = None,
    ) -> dict[str, Path]:
        """Write ``{level}_embeddings.npy`` and update/create embedding_index."""
        out_dir = Path(embeddings_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if result.level == "book":
            npy_path = out_dir / "book_embedding.npy"
        else:
            npy_path = out_dir / f"{result.level}_embeddings.npy"
        idx_path = Path(index_path) if index_path else out_dir / "embedding_index.parquet"

        # Merge with existing index rows for other levels when present.
        new_index = result.index_frame()
        if extra_index_columns:
            for key, values in extra_index_columns.items():
                new_index[key] = list(values)
        if idx_path.exists():
            try:
                existing = pd.read_parquet(idx_path)
                existing = existing[existing["level"] != result.level]
                merged = pd.concat([existing, new_index], ignore_index=True)
            except Exception:  # noqa: BLE001
                merged = new_index
        else:
            merged = new_index
        # Re-number rows per level for clarity; store global row for this file separately.
        write_npy(npy_path, result.embeddings)
        write_parquet(idx_path, merged)
        meta_path = out_dir / f"{result.level}_embeddings_meta.json"
        from book_analyzer.persistence.io import write_json

        write_json(meta_path, result.to_meta())
        return {"embeddings": npy_path, "index": idx_path, "meta": meta_path}


# ================================================================= helpers ===


def cosine_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity. Assumes L2-normalized rows when possible."""
    arr = np.asarray(embeddings, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    normalized = arr / norms
    # Non-finite rows → zero contribution (avoid NaN pollution in sims).
    bad = ~np.isfinite(normalized).all(axis=1)
    if np.any(bad):
        normalized = normalized.copy()
        normalized[bad] = 0.0
    return normalized @ normalized.T


def pairwise_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors (not a claim of identical meaning)."""
    va = np.asarray(a, dtype=np.float64).ravel()
    vb = np.asarray(b, dtype=np.float64).ravel()
    na = np.linalg.norm(va)
    nb = np.linalg.norm(vb)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def top_similar(
    embeddings: np.ndarray,
    ids: Sequence[str],
    *,
    query_index: int | None = None,
    query_vector: np.ndarray | None = None,
    top_k: int = 10,
    exclude_self: bool = True,
) -> list[dict[str, Any]]:
    """Return top-k nearest neighbors by cosine similarity.

    Results include an explicit caveat that proximity ≠ identical meaning.
    """
    arr = np.asarray(embeddings, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[0] == 0 or top_k <= 0:
        return []
    id_list = list(ids)
    if len(id_list) != arr.shape[0]:
        raise ValueError("ids length must match embeddings rows")

    if query_vector is not None:
        q = np.asarray(query_vector, dtype=np.float64).ravel()
    elif query_index is not None:
        if query_index < 0 or query_index >= arr.shape[0]:
            return []
        q = arr[query_index]
    else:
        raise ValueError("Provide query_index or query_vector")

    if q.size != arr.shape[1]:
        raise ValueError("query_vector dim must match embedding dim")

    sims = (arr @ q) / (
        np.maximum(np.linalg.norm(arr, axis=1), 1e-12) * max(float(np.linalg.norm(q)), 1e-12)
    )
    sims = np.nan_to_num(sims, nan=0.0, posinf=0.0, neginf=0.0)
    order = np.argsort(-sims)
    out: list[dict[str, Any]] = []
    for idx in order:
        i = int(idx)
        if exclude_self and query_index is not None and i == query_index:
            continue
        out.append(
            {
                "id": id_list[i],
                "row": i,
                "cosine_similarity": float(sims[i]),
                "note": "Proximity indicates embedding similarity, not identical meaning.",
            }
        )
        if len(out) >= top_k:
            break
    return out


def semantic_recurrence(
    embeddings: np.ndarray,
    ids: Sequence[str],
    *,
    positions: Sequence[float] | None = None,
    threshold: float = 0.75,
    min_separation: int = 5,
) -> list[dict[str, Any]]:
    """Find pairs of units that recur semantically above *threshold*.

    ``min_separation`` avoids marking adjacent/near-adjacent units as recurrence.
    """
    arr = np.asarray(embeddings, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    n = arr.shape[0]
    if n < 2 or min_separation < 1:
        return []
    if len(ids) != n:
        raise ValueError("ids length must match embeddings rows")
    sims = cosine_similarity_matrix(arr)
    pos = list(positions) if positions is not None else [i / max(n - 1, 1) for i in range(n)]
    if len(pos) != n:
        pos = [i / max(n - 1, 1) for i in range(n)]
    hits: list[dict[str, Any]] = []
    for i in range(n):
        for j in range(i + min_separation, n):
            score = float(sims[i, j])
            if not np.isfinite(score):
                continue
            if score >= threshold:
                hits.append(
                    {
                        "id_a": ids[i],
                        "id_b": ids[j],
                        "row_a": i,
                        "row_b": j,
                        "cosine_similarity": score,
                        "position_a": float(pos[i]),
                        "position_b": float(pos[j]),
                        "span": abs(j - i),
                        "kind": "semantic_recurrence_candidate",
                        "note": (
                            "High cosine similarity suggests related content in "
                            "embedding space; it does not prove paraphrase or identical meaning."
                        ),
                    }
                )
    hits.sort(key=lambda r: -r["cosine_similarity"])
    return hits


def detect_outliers(
    embeddings: np.ndarray,
    ids: Sequence[str],
    *,
    z_threshold: float = 2.5,
) -> list[dict[str, Any]]:
    """Flag units far from the centroid in embedding space (measurement)."""
    arr = np.asarray(embeddings, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[0] == 0:
        return []
    if len(ids) != arr.shape[0]:
        raise ValueError("ids length must match embeddings rows")
    # Drop non-finite rows from centroid estimate; still score all rows.
    finite_mask = np.isfinite(arr).all(axis=1)
    if not np.any(finite_mask):
        return []
    centroid = arr[finite_mask].mean(axis=0)
    dists = np.linalg.norm(arr - centroid, axis=1)
    dists = np.where(np.isfinite(dists), dists, np.nan)
    mu = float(np.nanmean(dists))
    sd = float(np.nanstd(dists))
    if not np.isfinite(sd) or sd < 1e-12:
        return []
    z = (dists - mu) / sd
    out: list[dict[str, Any]] = []
    for i, (d, zi) in enumerate(zip(dists, z)):
        if not np.isfinite(zi) or not np.isfinite(d):
            continue
        if zi >= z_threshold:
            out.append(
                {
                    "id": ids[i],
                    "row": i,
                    "distance_to_centroid": float(d),
                    "z_score": float(zi),
                    "kind": "embedding_outlier",
                    "note": "Outlier status is relative to corpus centroid, not a literary judgment.",
                }
            )
    out.sort(key=lambda r: -r["z_score"])
    return out


def semantic_drift(
    embeddings: np.ndarray,
    *,
    window: int = 20,
) -> dict[str, Any]:
    """Measure sequential drift as mean distance between adjacent window means."""
    arr = np.asarray(embeddings, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    n = arr.shape[0]
    if n < 2:
        return {
            "n": n,
            "mean_step_distance": 0.0,
            "cumulative_drift": 0.0,
            "window_distances": [],
            "kind": "measurement",
        }
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    w = max(1, min(window, n))
    centers: list[np.ndarray] = []
    for start in range(0, n - w + 1, max(1, w // 2)):
        centers.append(arr[start : start + w].mean(axis=0))
    if len(centers) < 2:
        step_dists = np.linalg.norm(arr[1:] - arr[:-1], axis=1)
        step = float(np.mean(step_dists)) if step_dists.size else 0.0
        return {
            "n": n,
            "mean_step_distance": step,
            "cumulative_drift": float(np.linalg.norm(arr[-1] - arr[0])),
            "window_distances": [],
            "kind": "measurement",
        }
    dists = [
        float(np.linalg.norm(centers[i + 1] - centers[i]))
        for i in range(len(centers) - 1)
    ]
    return {
        "n": n,
        "window": w,
        "mean_step_distance": float(np.mean(dists)) if dists else 0.0,
        "cumulative_drift": float(sum(dists)),
        "window_distances": dists,
        "kind": "measurement",
        "note": "Drift quantifies embedding trajectory change, not thematic identity.",
    }


def pool_embeddings(
    embeddings: np.ndarray,
    group_ids: Sequence[str],
    *,
    normalize: bool = True,
) -> EmbeddingResult:
    """Mean-pool embeddings by group id (e.g. sentences → chapters)."""
    arr = np.asarray(embeddings, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    dim = int(arr.shape[1]) if arr.ndim == 2 else 0
    group_list = list(group_ids)
    if arr.shape[0] == 0 or not group_list:
        return EmbeddingResult(
            level="chapter",
            embeddings=np.zeros((0, dim), dtype=np.float32),
            ids=[],
            model_name="pooled",
            device="cpu",
        )
    if len(group_list) != arr.shape[0]:
        raise ValueError("group_ids length must match embeddings rows")
    groups: dict[str, list[int]] = {}
    for i, gid in enumerate(group_list):
        groups.setdefault(str(gid), []).append(i)
    ids = list(groups.keys())
    rows = []
    for gid in ids:
        idxs = groups[gid]
        block = arr[idxs]
        # Mean over finite values per dim; all-NaN dims → 0.
        with np.errstate(all="ignore"):
            vec = np.nanmean(block, axis=0)
        vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
        rows.append(vec)
    if not rows:
        return EmbeddingResult(
            level="chapter",
            embeddings=np.zeros((0, dim), dtype=np.float32),
            ids=[],
            model_name="pooled",
            device="cpu",
        )
    out = np.vstack(rows).astype(np.float32)
    if normalize:
        out = _l2_normalize(out)
    return EmbeddingResult(
        level="chapter",
        embeddings=out,
        ids=ids,
        model_name="pooled",
        device="cpu",
        meta={"pooled_from": len(group_ids), "method": "mean"},
    )


def availability() -> dict[str, Any]:
    """Report whether sentence-transformers is usable."""
    return {
        "sentence_transformers": _HAS_ST,
        "reason": None if _HAS_ST else _UNAVAILABLE_REASON,
        "default_model": DEFAULT_MODEL,
    }


def _extract_texts_ids(
    items: Sequence[Any],
    text_key: str,
    id_key: str,
    level: str,
) -> tuple[list[str], list[str]]:
    texts: list[str] = []
    ids: list[str] = []
    for i, item in enumerate(items):
        if isinstance(item, str):
            texts.append(item)
            ids.append(f"{level}_{i:06d}")
        elif isinstance(item, Mapping):
            texts.append(str(item.get(text_key, "") or ""))
            ids.append(str(item.get(id_key) or item.get("id") or f"{level}_{i:06d}"))
        else:
            texts.append(str(getattr(item, text_key, getattr(item, "text", "")) or ""))
            ids.append(
                str(
                    getattr(item, id_key, None)
                    or getattr(item, "id", None)
                    or f"{level}_{i:06d}"
                )
            )
    return texts, ids


def _chunk_text(text: str, *, max_chars: int = 100_000, chunk_size: int = 2000) -> list[str]:
    text = text or ""
    if not text:
        return []
    truncated = text[:max_chars]
    if len(truncated) <= chunk_size:
        return [truncated]
    chunks: list[str] = []
    for i in range(0, len(truncated), chunk_size):
        chunks.append(truncated[i : i + chunk_size])
    return chunks


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return arr / norms
