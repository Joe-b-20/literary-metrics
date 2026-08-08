"""Emotion classification with full score distributions per sentence.

Uses ``j-hartmann/emotion-english-distilroberta-base`` by default.
Long sentences are chunked with overlap and combined by length-weighted averaging.
Supports CPU and CUDA.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from book_analyzer.analysis._common import (
    aggregate_by,
    entropy,
    normalize_units,
    volatility,
)
from book_analyzer.analysis._provenance import (
    package_versions,
    resolve_model_revision,
)
from book_analyzer.text.language import DEFAULT_MIN_CONFIDENCE, english_gate

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "j-hartmann/emotion-english-distilroberta-base"
DEFAULT_LABELS = ("anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise")

# Documented chunking method
CHUNK_METHOD = (
    "Long sentences exceeding max_chars are split into overlapping character windows "
    "(chunk_size, chunk_overlap). Each chunk is scored independently. Chunk scores are "
    "combined by length-weighted mean: weight_i = len(chunk_i) / sum(len(chunk_j)). "
    "No silent truncation: original length and chunk_count are recorded."
)


def analyze_emotion(
    sentences: Sequence[Any] | None = None,
    *,
    book_id: str | None = None,
    model_name: str = DEFAULT_MODEL,
    device: str | None = None,
    batch_size: int = 16,
    max_chars: int = 400,
    chunk_size: int = 350,
    chunk_overlap: int = 50,
    pipeline: Any | None = None,
    language: str | None = None,
    language_confidence: float | None = None,
    language_status: str | None = None,
    min_language_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> dict[str, Any]:
    """Return full emotion score vectors per sentence plus aggregates.

    The default model (``j-hartmann/emotion-english-distilroberta-base``) is
    English-only. When ``language_status`` is provided (i.e. language
    detection ran upstream) and the detected language is not confidently
    English, emotion classification is marked unavailable instead of being
    silently run on unsupported text. Callers that omit the
    language arguments entirely (e.g. direct unit tests) keep the historical
    English-assumed behavior.

    Never stores only the top label — all class scores are retained.
    """
    if language is not None or language_status is not None:
        allowed, reason = english_gate(
            language,
            language_confidence,
            status=language_status,
            min_confidence=min_language_confidence,
        )
        if not allowed:
            return _unavailable_emotion(book_id, reason, language=language, language_confidence=language_confidence)

    units = normalize_units(sentences or [])
    if not units:
        return _empty_emotion(book_id)

    clf, resolved_device, err = _ensure_pipeline(pipeline, model_name, device)
    if clf is None:
        return {
            "sentence": pd.DataFrame(),
            "paragraph": pd.DataFrame(),
            "chapter": pd.DataFrame(),
            "book_summary": pd.DataFrame(),
            "transitions": pd.DataFrame(),
            "meta": {
                "kind": "measurement",
                "status": "unavailable",
                "book_id": book_id,
                "reason": err,
                "chunk_method": CHUNK_METHOD,
            },
        }

    # HF text-classification pipeline returns label names from model config
    try:
        labels = sorted(
            {clf.model.config.id2label[i] for i in range(len(clf.model.config.id2label))}
        )
    except Exception:  # noqa: BLE001
        labels = list(DEFAULT_LABELS)

    chunk_size = max(1, int(chunk_size))
    chunk_overlap = max(0, min(int(chunk_overlap), chunk_size - 1))
    max_chars = max(1, int(max_chars))
    batch_size = max(1, int(batch_size))

    rows: list[dict[str, Any]] = []
    # Process one-by-one for robust chunking; batch plain short sentences when possible
    short_batch: list[tuple[int, Any, str]] = []
    pending: list[tuple[int, Any]] = list(enumerate(units))

    for idx, u in pending:
        text = u.text or ""
        try:
            if len(text) <= max_chars:
                short_batch.append((idx, u, text))
                if len(short_batch) >= batch_size:
                    rows.extend(_score_batch(clf, short_batch, labels))
                    short_batch = []
            else:
                # Flush short batch first to preserve approximate order
                if short_batch:
                    rows.extend(_score_batch(clf, short_batch, labels))
                    short_batch = []
                rows.append(
                    _score_long(clf, idx, u, text, labels, chunk_size, chunk_overlap)
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Emotion scoring failed for %s: %s", u.sentence_id, exc)
            rows.append(_error_row(u, labels, str(exc), idx=idx))

    if short_batch:
        rows.extend(_score_batch(clf, short_batch, labels))

    # Sort by original index stored in _idx
    rows.sort(key=lambda r: r.pop("_idx", 0))
    sent_df = pd.DataFrame(rows)

    label_cols = [c for c in labels if c in sent_df.columns]
    para_df = aggregate_by(sent_df, ["paragraph_id"], label_cols + ["intensity", "emotion_entropy"], how="mean")
    chap_df = aggregate_by(sent_df, ["chapter_id"], label_cols + ["intensity", "emotion_entropy"], how="mean")

    book_summary = _book_summary(sent_df, label_cols, book_id)
    transitions = _transitions(sent_df)

    return {
        "sentence": sent_df,
        "paragraph": para_df,
        "chapter": chap_df,
        "book_summary": book_summary,
        "transitions": transitions,
        "meta": {
            "kind": "measurement",
            "status": "ok",
            "book_id": book_id,
            "model_name": model_name,
            "model_revision": resolve_model_revision(model_name),
            "device": resolved_device,
            "package_versions": package_versions(["transformers", "torch"]),
            "labels": label_cols,
            "chunk_method": CHUNK_METHOD,
            "batch_size": batch_size,
            "max_chars": max_chars,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "truncation": "transformers pipeline truncation=True (model max length)",
            "interpretation_note": (
                "Emotion scores are model outputs, not ground-truth feelings of characters or readers."
            ),
        },
    }


def compute_emotion(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return analyze_emotion(*args, **kwargs)


def _ensure_pipeline(
    pipeline: Any | None,
    model_name: str,
    device: str | None,
) -> tuple[Any | None, str, str | None]:
    if pipeline is not None:
        return pipeline, device or "provided", None
    try:
        import torch
        from transformers import pipeline as hf_pipeline
    except ImportError as exc:
        return None, "none", f"transformers/torch unavailable: {exc}"

    if device is None:
        resolved = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        resolved = device
    device_arg: Any
    if resolved == "cuda":
        device_arg = 0
    elif resolved == "cpu":
        device_arg = -1
    else:
        device_arg = resolved

    try:
        clf = hf_pipeline(
            "text-classification",
            model=model_name,
            top_k=None,  # return all scores
            truncation=True,
            device=device_arg,
        )
        return clf, resolved, None
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to load emotion model %s: %s", model_name, exc)
        return None, resolved, f"Failed to load emotion model '{model_name}': {exc}"


def _score_batch(
    clf: Any,
    batch: list[tuple[int, Any, str]],
    labels: list[str],
) -> list[dict[str, Any]]:
    texts = [t for _, _, t in batch]
    try:
        outputs = clf(texts)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Batch emotion scoring failed, falling back per-item: %s", exc)
        out = []
        for idx, u, text in batch:
            try:
                single = clf(text)
                out.append(_row_from_scores(idx, u, _normalize_output(single), labels, chunk_count=1, original_len=len(text)))
            except Exception as exc2:  # noqa: BLE001
                out.append(_error_row(u, labels, str(exc2), idx=idx))
        return out

    rows = []
    for (idx, u, text), scores in zip(batch, outputs):
        rows.append(
            _row_from_scores(
                idx,
                u,
                _normalize_output(scores),
                labels,
                chunk_count=1,
                original_len=len(text),
            )
        )
    return rows


def _score_long(
    clf: Any,
    idx: int,
    u: Any,
    text: str,
    labels: list[str],
    chunk_size: int,
    chunk_overlap: int,
) -> dict[str, Any]:
    chunks = _chunk_text(text, chunk_size=chunk_size, overlap=chunk_overlap)
    if not chunks:
        return _error_row(u, labels, "empty after chunking", idx=idx)
    weights = np.asarray([len(c) for c in chunks], dtype=float)
    total_w = float(weights.sum())
    if total_w <= 0:
        return _error_row(u, labels, "empty after chunking", idx=idx)
    weights = weights / total_w
    accum = {lab: 0.0 for lab in labels}
    scored_any = False
    for chunk, w in zip(chunks, weights):
        try:
            scores = _normalize_output(clf(chunk))
            scored_any = True
            for lab, val in scores.items():
                accum[lab] = accum.get(lab, 0.0) + w * val
        except Exception as exc:  # noqa: BLE001
            logger.warning("Chunk emotion failed for %s: %s", u.sentence_id, exc)
    if not scored_any:
        return _error_row(u, labels, "all chunks failed", idx=idx)
    # Preserve caller labels; append any unexpected model labels for this row only.
    row_labels = list(dict.fromkeys([*labels, *accum.keys()]))
    return _row_from_scores(
        idx,
        u,
        accum,
        row_labels,
        chunk_count=len(chunks),
        original_len=len(text),
        chunked=True,
    )


def _chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    text = text or ""
    if not text.strip():
        return []
    chunk_size = max(1, int(chunk_size))
    overlap = max(0, min(int(overlap), chunk_size - 1))
    if len(text) <= chunk_size:
        return [text]
    step = max(1, chunk_size - overlap)
    chunks = []
    for start in range(0, len(text), step):
        chunk = text[start : start + chunk_size]
        if chunk.strip():
            chunks.append(chunk)
        if start + chunk_size >= len(text):
            break
    return chunks


def _normalize_output(raw: Any) -> dict[str, float]:
    """Convert HF pipeline output to {label: score}."""
    # Possible shapes: [[{label,score},...]] or [{label,score},...]
    items = raw
    if isinstance(raw, list) and raw and isinstance(raw[0], list):
        items = raw[0]
    if isinstance(items, dict):
        return {str(items["label"]).lower(): float(items["score"])}
    if not items:
        return {}
    out: dict[str, float] = {}
    for item in items:
        if not isinstance(item, Mapping):
            continue
        label = item.get("label")
        if label is None:
            continue
        out[str(label).lower()] = float(item.get("score", 0.0))
    return out


def _row_from_scores(
    idx: int,
    u: Any,
    scores: dict[str, float],
    labels: list[str],
    *,
    chunk_count: int,
    original_len: int,
    chunked: bool = False,
) -> dict[str, Any]:
    # Ensure all labels present
    vec = {lab: float(scores.get(lab, 0.0)) for lab in labels}
    for lab, val in scores.items():
        if lab not in vec:
            vec[lab] = float(val)
    # Renormalize lightly if needed
    s = sum(vec.values())
    if s > 0 and abs(s - 1.0) > 0.05:
        vec = {k: v / s for k, v in vec.items()}

    intensity = float(max(vec.values())) if vec else 0.0
    # Intensity excluding neutral when present
    non_neu = {k: v for k, v in vec.items() if k != "neutral"}
    intensity_excl_neutral = float(max(non_neu.values())) if non_neu else intensity
    ent = entropy(list(vec.values()))
    ranked = sorted(vec.items(), key=lambda kv: kv[1], reverse=True)
    dominant = ranked[0][0] if ranked else None
    secondary = ranked[1][0] if len(ranked) > 1 else None

    row = {
        "_idx": idx,
        "sentence_id": u.sentence_id,
        "paragraph_id": u.paragraph_id,
        "chapter_id": u.chapter_id,
        "position": u.position,
        **vec,
        "dominant_emotion": dominant,
        "secondary_emotion": secondary,
        "intensity": intensity,
        "intensity_excl_neutral": intensity_excl_neutral,
        "emotion_entropy": ent,
        "chunk_count": chunk_count,
        "original_n_chars": original_len,
        "chunked": chunked,
        "kind": "measurement",
    }
    return row


def _error_row(u: Any, labels: list[str], error: str, idx: int = 0) -> dict[str, Any]:
    row = {
        "_idx": idx,
        "sentence_id": u.sentence_id,
        "paragraph_id": u.paragraph_id,
        "chapter_id": u.chapter_id,
        "position": u.position,
        "dominant_emotion": None,
        "secondary_emotion": None,
        "intensity": np.nan,
        "intensity_excl_neutral": np.nan,
        "emotion_entropy": np.nan,
        "chunk_count": 0,
        "original_n_chars": len(u.text or ""),
        "chunked": False,
        "error": error,
        "kind": "measurement",
    }
    for lab in labels:
        row[lab] = np.nan
    return row


def _book_summary(sent_df: pd.DataFrame, labels: list[str], book_id: str | None) -> pd.DataFrame:
    if sent_df.empty:
        return pd.DataFrame()
    row: dict[str, Any] = {"book_id": book_id, "n_sentences": int(len(sent_df))}
    for lab in labels:
        if lab in sent_df:
            row[f"{lab}_mean"] = float(sent_df[lab].mean())
            row[f"{lab}_std"] = float(sent_df[lab].std(ddof=0))
    row["intensity_mean"] = float(sent_df["intensity"].mean()) if "intensity" in sent_df else np.nan
    row["intensity_volatility"] = volatility(sent_df["intensity"].fillna(0).tolist()) if "intensity" in sent_df else np.nan
    row["entropy_mean"] = float(sent_df["emotion_entropy"].mean()) if "emotion_entropy" in sent_df else np.nan
    # Diversity: entropy of dominant-label distribution
    if "dominant_emotion" in sent_df:
        counts = Counter(sent_df["dominant_emotion"].dropna().tolist())
        total = sum(counts.values()) or 1
        row["dominant_label_entropy"] = entropy([c / total for c in counts.values()])
        row["emotional_diversity"] = len(counts)
    row["kind"] = "measurement"
    row["note"] = "Distributional summary only; not a single emotion label for the book."
    return pd.DataFrame([row])


def _transitions(sent_df: pd.DataFrame) -> pd.DataFrame:
    if sent_df.empty or "dominant_emotion" not in sent_df:
        return pd.DataFrame()
    df = sent_df.sort_values("position").reset_index(drop=True)
    rows = []
    prev = None
    for i, row in df.iterrows():
        cur = row.get("dominant_emotion")
        if prev is not None and cur is not None and cur != prev:
            rows.append(
                {
                    "index": int(i),
                    "sentence_id": row["sentence_id"],
                    "position": row["position"],
                    "from_emotion": prev,
                    "to_emotion": cur,
                    "intensity": row.get("intensity"),
                    "kind": "measurement",
                }
            )
        prev = cur
    # Transition matrix summary
    matrix: Counter[tuple[str, str]] = Counter()
    for r in rows:
        matrix[(r["from_emotion"], r["to_emotion"])] += 1
    matrix_df = pd.DataFrame(
        [
            {"from_emotion": a, "to_emotion": b, "count": c, "kind": "measurement"}
            for (a, b), c in matrix.most_common()
        ]
    )
    events = pd.DataFrame(rows)
    # Attach matrix as attribute via concat marker — return both in one frame with type
    if not matrix_df.empty:
        matrix_df["record_type"] = "transition_count"
    if not events.empty:
        events["record_type"] = "transition_event"
    return pd.concat([events, matrix_df], ignore_index=True) if not events.empty or not matrix_df.empty else pd.DataFrame()


def _empty_emotion(book_id: str | None = None) -> dict[str, Any]:
    return {
        "sentence": pd.DataFrame(),
        "paragraph": pd.DataFrame(),
        "chapter": pd.DataFrame(),
        "book_summary": pd.DataFrame(),
        "transitions": pd.DataFrame(),
        "meta": {
            "kind": "measurement",
            "status": "empty",
            "book_id": book_id,
            "reason": "No sentences provided.",
            "chunk_method": CHUNK_METHOD,
        },
    }


def _unavailable_emotion(
    book_id: str | None,
    reason: str | None,
    *,
    language: str | None = None,
    language_confidence: float | None = None,
) -> dict[str, Any]:
    return {
        "sentence": pd.DataFrame(),
        "paragraph": pd.DataFrame(),
        "chapter": pd.DataFrame(),
        "book_summary": pd.DataFrame(),
        "transitions": pd.DataFrame(),
        "meta": {
            "kind": "measurement",
            "status": "unavailable",
            "book_id": book_id,
            "reason": reason or "Emotion model is English-only and was not applied.",
            "language": language,
            "language_confidence": language_confidence,
            "chunk_method": CHUNK_METHOD,
        },
    }
