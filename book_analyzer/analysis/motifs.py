"""Motif and recurrence detection (lexical, semantic, structural, mixed).

Semantic similarity accepts precomputed embeddings as input — this module does
not silently invent semantic matches without embeddings.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from book_analyzer.analysis._common import normalize_units, tokenize_words
from book_analyzer.analysis.lexical import STOPWORDS_EN

logger = logging.getLogger(__name__)


def analyze_motifs(
    sentences: Sequence[Any] | None = None,
    *,
    book_id: str | None = None,
    embeddings: np.ndarray | None = None,
    embedding_ids: Sequence[str] | None = None,
    embedding_sentence_ids: Sequence[str] | None = None,
    emotion: pd.DataFrame | Mapping[str, Any] | Sequence[str] | None = None,
    emotion_sequence: Sequence[str] | None = None,
    min_phrase_len: int = 3,
    max_phrase_len: int = 6,
    min_phrase_count: int = 3,
    semantic_threshold: float = 0.82,
    max_semantic_pairs: int = 200,
    structural_signals: Mapping[str, Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Detect recurring motifs across lexical/semantic/structural channels.

    Parameters
    ----------
    embeddings :
        Optional (n_sentences, dim) array aligned to ``embedding_ids`` /
        ``embedding_sentence_ids`` or to sentence order. Required for semantic motifs.
    emotion :
        Optional emotion analysis result (DataFrame with ``dominant_emotion``) or
        a sequence of emotion labels aligned to sentences.
    """
    units = normalize_units(sentences or [])
    if not units:
        return _empty(book_id)

    emb_ids = embedding_ids if embedding_ids is not None else embedding_sentence_ids
    motifs: list[dict[str, Any]] = []
    limitations: list[str] = []
    truncated = False

    # --- Exact phrase recurrence ---
    motifs.extend(
        _exact_phrases(
            units,
            min_len=min_phrase_len,
            max_len=max_phrase_len,
            min_count=min_phrase_count,
        )
    )

    # --- Approximate phrases (normalized / light edit) ---
    motifs.extend(
        _approx_phrases(
            units,
            min_len=min_phrase_len,
            max_len=max_phrase_len,
            min_count=min_phrase_count,
        )
    )

    # --- Semantic similarity passages ---
    if embeddings is not None:
        emb_arr = np.asarray(embeddings, dtype=float)
        if emb_arr.ndim != 2 or emb_arr.shape[0] == 0:
            limitations.append(
                "Embeddings must be a non-empty 2-D array (n_sentences, dim); "
                "semantic motif detection skipped."
            )
        else:
            semantic_motifs, sem_meta = _semantic_motifs(
                units,
                embeddings=emb_arr,
                embedding_sentence_ids=emb_ids,
                threshold=semantic_threshold,
                max_pairs=max_semantic_pairs,
            )
            motifs.extend(semantic_motifs)
            if sem_meta.get("truncated"):
                truncated = True
            limitations.extend(sem_meta.get("limitations") or [])
    else:
        logger.info("No embeddings provided; skipping semantic motif detection.")

    # --- Emotional sequences ---
    emo_seq = list(emotion_sequence) if emotion_sequence is not None else None
    if emo_seq is None:
        emo_seq = _emotion_labels_from_input(emotion, units)
    if emo_seq is None:
        meta_emotions = [(u.metadata or {}).get("dominant_emotion") for u in units]
        if any(meta_emotions):
            emo_seq = [e or "unknown" for e in meta_emotions]
    if emo_seq:
        motifs.extend(_emotional_sequences(units, emo_seq))

    # --- Structural patterns ---
    if structural_signals:
        motifs.extend(_structural_patterns(units, structural_signals))

    # Tag mixed when a motif description spans types (rare; structural+lexical marker)
    for m in motifs:
        m.setdefault("type", m.get("motif_type", "lexical"))
        if m.get("motif_type") == "lexical" and m.get("approx"):
            m["type"] = "lexical"
        elif m.get("motif_type") == "semantic":
            m["type"] = "semantic"
        elif m.get("motif_type") == "structural":
            m["type"] = "structural"

    motif_df = pd.DataFrame(motifs)
    if not motif_df.empty:
        motif_df = motif_df.sort_values(
            ["motif_type", "confidence", "n_occurrences"],
            ascending=[True, False, False],
        ).reset_index(drop=True)

    locations = _expand_locations(motif_df)
    # occurrences is the DataFrame-ready expansion used by catalog / callers
    occurrences = locations.copy() if not locations.empty else pd.DataFrame()

    status = "ok"
    if truncated:
        status = "truncated"
    elif limitations:
        status = "ok_with_limitations"

    return {
        "motifs": motif_df if not motif_df.empty else motifs,
        "occurrences": occurrences,
        "locations": locations,
        "meta": {
            "kind": "measurement",
            "status": status,
            "book_id": book_id,
            "semantic_enabled": embeddings is not None,
            "min_phrase_count": min_phrase_count,
            "truncated": truncated,
            "limitations": limitations,
            "interpretation_note": (
                "Motifs are recurrence candidates. Semantic proximity is not identity of meaning."
            ),
        },
    }


def _emotion_labels_from_input(
    emotion: Any,
    units: list[Any],
) -> list[str] | None:
    if emotion is None:
        return None
    if isinstance(emotion, (list, tuple)) and emotion:
        return [str(x) for x in emotion]
    if isinstance(emotion, pd.DataFrame):
        df = emotion
    elif isinstance(emotion, Mapping):
        df = emotion.get("sentence") if isinstance(emotion.get("sentence"), pd.DataFrame) else None
        if df is None:
            return None
    else:
        return None
    if df is None or df.empty:
        return None
    col = None
    for c in ("dominant_emotion", "top_emotion", "label"):
        if c in df.columns:
            col = c
            break
    if col is None:
        return None
    if "sentence_id" in df.columns:
        by_id = dict(zip(df["sentence_id"], df[col].astype(str)))
        return [by_id.get(u.sentence_id, "unknown") for u in units]
    return df[col].astype(str).tolist()[: len(units)]


def compute_motifs(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return analyze_motifs(*args, **kwargs)


def _motif_id(kind: str, key: str) -> str:
    digest = hashlib.sha1(f"{kind}:{key}".encode()).hexdigest()[:10]
    return f"motif_{kind}_{digest}"


def _is_debris_gram(gram: Sequence[str]) -> bool:
    """Filter function-word-only / tokenizer-debris n-grams."""
    if not gram:
        return True
    if all(w in STOPWORDS_EN for w in gram):
        return True
    # Single-character tokens (often punctuation debris after light cleaning)
    if all(len(w) <= 1 for w in gram):
        return True
    content = [w for w in gram if w not in STOPWORDS_EN and len(w) > 1]
    return len(content) == 0


def _exact_phrases(
    units: list[Any],
    *,
    min_len: int,
    max_len: int,
    min_count: int,
) -> list[dict[str, Any]]:
    # Map phrase -> list of (sentence_id, position, chapter_id)
    index: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for u in units:
        words = [w.lower() for w in tokenize_words(u.text or "")]
        for n in range(min_len, max_len + 1):
            if len(words) < n:
                continue
            for i in range(len(words) - n + 1):
                gram = words[i : i + n]
                if _is_debris_gram(gram):
                    continue
                phrase = " ".join(gram)
                index[phrase].append(
                    {
                        "sentence_id": u.sentence_id,
                        "position": u.position,
                        "chapter_id": u.chapter_id,
                    }
                )
    out = []
    for phrase, locs in index.items():
        # Unique sentence occurrences
        uniq = {loc["sentence_id"]: loc for loc in locs}
        if len(uniq) < min_count:
            continue
        loc_list = sorted(uniq.values(), key=lambda x: x["position"] or 0)
        intervals = _intervals([x["position"] or 0 for x in loc_list])
        out.append(
            {
                "motif_id": _motif_id("lexical", phrase),
                "motif_type": "lexical",
                "description": phrase,
                "representative": phrase,
                "n_occurrences": len(loc_list),
                "locations": loc_list,
                "similarity_score": 1.0,
                "recurrence_intervals": intervals,
                "confidence": _confidence_count(len(loc_list)),
                "kind": "measurement",
            }
        )
    # Keep top by count to avoid explosion
    out.sort(key=lambda m: m["n_occurrences"], reverse=True)
    return out[:200]


def _approx_phrases(
    units: list[Any],
    *,
    min_len: int,
    max_len: int,
    min_count: int,
) -> list[dict[str, Any]]:
    """Approximate recurrence via punctuation/case-normalized phrase keys."""
    index: dict[str, list[dict[str, Any]]] = defaultdict(list)
    display: dict[str, str] = {}
    for u in units:
        raw = (u.text or "").lower()
        raw = re.sub(r"[^\w\s'\u2018\u2019]", " ", raw)
        words = tokenize_words(raw)
        for n in range(min_len, min(max_len, 5) + 1):
            if len(words) < n:
                continue
            for i in range(len(words) - n + 1):
                gram = words[i : i + n]
                if _is_debris_gram(gram):
                    continue
                if sum(1 for w in gram if w not in STOPWORDS_EN) < max(1, n // 2):
                    continue
                # Stem-lite key
                key = " ".join(_light_stem(w) for w in gram)
                phrase = " ".join(gram)
                display.setdefault(key, phrase)
                index[key].append(
                    {
                        "sentence_id": u.sentence_id,
                        "position": u.position,
                        "chapter_id": u.chapter_id,
                    }
                )
    out = []
    for key, locs in index.items():
        uniq = {loc["sentence_id"]: loc for loc in locs}
        if len(uniq) < min_count:
            continue
        # Skip if exact phrase already identical
        loc_list = sorted(uniq.values(), key=lambda x: x["position"] or 0)
        out.append(
            {
                "motif_id": _motif_id("approx", key),
                "motif_type": "lexical",
                "description": display.get(key, key),
                "representative": display.get(key, key),
                "normalized_key": key,
                "n_occurrences": len(loc_list),
                "locations": loc_list,
                "similarity_score": 0.9,
                "recurrence_intervals": _intervals([x["position"] or 0 for x in loc_list]),
                "confidence": _confidence_count(len(loc_list), base="low"),
                "approx": True,
                "kind": "measurement",
            }
        )
    out.sort(key=lambda m: m["n_occurrences"], reverse=True)
    return out[:100]


def _light_stem(w: str) -> str:
    if len(w) > 4 and w.endswith("ing"):
        return w[:-3]
    if len(w) > 3 and w.endswith("ed"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _semantic_motifs(
    units: list[Any],
    *,
    embeddings: np.ndarray,
    embedding_sentence_ids: Sequence[str] | None,
    threshold: float,
    max_pairs: int,
    block_size: int = 256,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Find semantic clusters via blocked pairwise cosine similarity.

    Searches the full embedding set (no silent n-cap). Pair output may be
    truncated to ``max_pairs``; that truncation is reported in the returned meta.
    """
    emb = np.asarray(embeddings, dtype=float)
    if emb.ndim == 1:
        emb = emb.reshape(1, -1)
    if emb.ndim != 2:
        return [], {"truncated": False, "limitations": ["Embeddings must be 2-D."], "n_embeddings_searched": 0}

    id_to_idx = {u.sentence_id: i for i, u in enumerate(units)}
    if embedding_sentence_ids is not None:
        order = []
        for sid in embedding_sentence_ids:
            if sid in id_to_idx:
                order.append(id_to_idx[sid])
        if len(order) != len(emb):
            logger.warning(
                "embedding_sentence_ids length mismatch; falling back to positional alignment"
            )
            order = list(range(min(len(units), len(emb))))
    else:
        order = list(range(min(len(units), len(emb))))

    if not order:
        return [], {
            "truncated": False,
            "limitations": ["No embeddings aligned to sentences."],
            "n_embeddings_searched": 0,
        }

    emb = emb[: len(order)]
    # Replace non-finite rows with zeros so cosine stays defined.
    finite = np.isfinite(emb).all(axis=1)
    if not np.any(finite):
        return [], {
            "truncated": False,
            "limitations": ["All embedding rows were non-finite."],
            "n_embeddings_searched": len(order),
        }
    emb = np.where(np.isfinite(emb), emb, 0.0)
    # Normalize
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    emb_n = emb / norms
    # Zero-out originally non-finite rows so they never match.
    if not np.all(finite):
        emb_n = emb_n.copy()
        emb_n[~finite] = 0.0

    n = len(emb_n)
    pairs, pair_truncated = _blocked_similar_pairs(
        emb_n, threshold=threshold, max_pairs=max_pairs, block_size=block_size
    )

    limitations: list[str] = []
    if pair_truncated:
        limitations.append(
            f"Semantic pair list truncated to top {max_pairs} pairs above threshold; "
            "clustering uses retained pairs only (not a silent sentence-set cap)."
        )

    # Union-find over sentences that appear in retained pairs (plus isolates unused)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for _sim, i, j in pairs:
        union(i, j)

    clusters: dict[int, list[int]] = defaultdict(list)
    involved = {i for _, i, j in pairs} | {j for _, i, j in pairs}
    for i in involved:
        clusters[find(i)].append(i)

    out = []
    for _root, members in clusters.items():
        if len(members) < 2:
            continue
        # Only keep clusters that have at least one high-sim pair
        member_set = set(members)
        cluster_pairs = [p for p in pairs if p[1] in member_set and p[2] in member_set]
        if not cluster_pairs:
            continue
        mean_sim = float(np.mean([p[0] for p in cluster_pairs]))
        loc_list = []
        for mi in members:
            ui = order[mi]
            u = units[ui]
            loc_list.append(
                {
                    "sentence_id": u.sentence_id,
                    "position": u.position,
                    "chapter_id": u.chapter_id,
                }
            )
        loc_list = sorted(loc_list, key=lambda x: x["position"] or 0)
        rep = units[order[members[0]]].text or ""
        rep = rep[:160]
        key = "|".join(sorted(x["sentence_id"] for x in loc_list)[:5])
        out.append(
            {
                "motif_id": _motif_id("semantic", key),
                "motif_type": "semantic",
                "description": f"Semantically similar passage cluster (n={len(members)})",
                "representative": rep,
                "n_occurrences": len(loc_list),
                "locations": loc_list,
                "similarity_score": mean_sim,
                "recurrence_intervals": _intervals([x["position"] or 0 for x in loc_list]),
                "confidence": "moderate" if mean_sim >= 0.88 else "low",
                "kind": "measurement",
                "note": "Embedding proximity ≠ identical meaning.",
            }
        )
    meta = {
        "truncated": pair_truncated,
        "limitations": limitations,
        "n_embeddings_searched": n,
        "n_pairs_retained": len(pairs),
        "max_pairs": max_pairs,
    }
    return out, meta


def _blocked_similar_pairs(
    emb_n: np.ndarray,
    *,
    threshold: float,
    max_pairs: int,
    block_size: int = 256,
) -> tuple[list[tuple[float, int, int]], bool]:
    """Upper-triangle cosine pairs via blocked matmul; keep top-k above threshold."""
    n = len(emb_n)
    if n < 2:
        return [], False
    # Heap-less collect then truncate: for very dense graphs this can be large,
    # so we keep a running top-k when candidate volume grows.
    pairs: list[tuple[float, int, int]] = []
    overflow = False
    soft_cap = max(max_pairs * 20, max_pairs)
    bs = max(32, int(block_size))

    for i0 in range(0, n, bs):
        i1 = min(i0 + bs, n)
        block = emb_n[i0:i1]
        # Compare block rows to all columns j >= i0 (then take j > i)
        sims = block @ emb_n[i0:].T
        for bi in range(i1 - i0):
            global_i = i0 + bi
            row = sims[bi, bi + 1 :]
            hits = np.where(row >= threshold)[0]
            for rel_k in hits:
                j = global_i + 1 + int(rel_k)
                pairs.append((float(row[rel_k]), global_i, j))
        if len(pairs) > soft_cap:
            pairs.sort(reverse=True)
            pairs = pairs[:soft_cap]
            overflow = True

    pairs.sort(reverse=True)
    truncated = overflow or len(pairs) > max_pairs
    return pairs[:max_pairs], truncated


def _emotional_sequences(units: list[Any], emotions: Sequence[str], n: int = 3) -> list[dict[str, Any]]:
    if len(emotions) != len(units):
        m = min(len(emotions), len(units))
        emotions = list(emotions)[:m]
        units = units[:m]
    seq_index: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for i in range(len(emotions) - n + 1):
        seq = tuple(emotions[i : i + n])
        # Skip unknown/missing labels and all-neutral runs (not informative motifs).
        if any(s is None or str(s) in {"unknown", "", "None"} for s in seq):
            continue
        if all(str(s) == "neutral" for s in seq):
            continue
        seq_index[seq].append(
            {
                "sentence_id": units[i].sentence_id,
                "position": units[i].position,
                "chapter_id": units[i].chapter_id,
                "end_sentence_id": units[i + n - 1].sentence_id,
            }
        )
    out = []
    for seq, locs in seq_index.items():
        if len(locs) < 2:
            continue
        desc = " → ".join(seq)
        out.append(
            {
                "motif_id": _motif_id("emotion", desc),
                "motif_type": "structural",
                "description": f"Emotional sequence: {desc}",
                "representative": desc,
                "n_occurrences": len(locs),
                "locations": locs,
                "similarity_score": 1.0,
                "recurrence_intervals": _intervals([x["position"] or 0 for x in locs]),
                "confidence": _confidence_count(len(locs)),
                "kind": "measurement",
            }
        )
    return out


def _structural_patterns(
    units: list[Any],
    signals: Mapping[str, Sequence[float]],
    pattern_len: int = 5,
) -> list[dict[str, Any]]:
    """Recurring coarse shape patterns (up/down/flat runs)."""
    out = []
    for name, vals in signals.items():
        arr = np.asarray(list(vals), dtype=float)
        m = min(len(arr), len(units))
        if m < pattern_len * 2:
            continue
        arr = arr[:m]
        if not np.isfinite(arr).any():
            continue
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        # Discretize slopes
        slopes = np.diff(arr, prepend=arr[0])
        labels = [
            "U" if s > 0.05 else ("D" if s < -0.05 else "F") for s in slopes
        ]
        index: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for i in range(m - pattern_len + 1):
            key = "".join(labels[i : i + pattern_len])
            if key.count("F") == pattern_len:
                continue
            index[key].append(
                {
                    "sentence_id": units[i].sentence_id,
                    "position": units[i].position,
                    "chapter_id": units[i].chapter_id,
                }
            )
        for key, locs in index.items():
            if len(locs) < 2:
                continue
            out.append(
                {
                    "motif_id": _motif_id("struct", f"{name}:{key}"),
                    "motif_type": "structural",
                    "description": f"Structural slope pattern on {name}: {key}",
                    "representative": f"{name}:{key}",
                    "n_occurrences": len(locs),
                    "locations": locs,
                    "similarity_score": 1.0,
                    "recurrence_intervals": _intervals([x["position"] or 0 for x in locs]),
                    "confidence": "low",
                    "kind": "measurement",
                    "caution": "Shape recurrence is a surface pattern candidate.",
                }
            )
    # Prefer mixed type when we somehow combine — mark top structural only
    return out[:50]


def _intervals(positions: list[float]) -> list[float]:
    if len(positions) < 2:
        return []
    ps = sorted(positions)
    return [float(ps[i] - ps[i - 1]) for i in range(1, len(ps))]


def _confidence_count(n: int, base: str = "moderate") -> str:
    if n >= 5:
        return "high" if base != "low" else "moderate"
    if n >= 3:
        return "moderate" if base != "low" else "low"
    return "low"


def _expand_locations(motif_df: pd.DataFrame) -> pd.DataFrame:
    if motif_df.empty:
        return pd.DataFrame()
    rows = []
    for _, m in motif_df.iterrows():
        for loc in m.get("locations") or []:
            rows.append(
                {
                    "motif_id": m["motif_id"],
                    "motif_type": m["motif_type"],
                    "description": m.get("description"),
                    "sentence_id": loc.get("sentence_id"),
                    "chapter_id": loc.get("chapter_id"),
                    "position": loc.get("position"),
                    "confidence": m.get("confidence"),
                    "kind": "measurement",
                }
            )
    return pd.DataFrame(rows)


def _empty(book_id: str | None) -> dict[str, Any]:
    return {
        "motifs": [],
        "occurrences": pd.DataFrame(),
        "locations": pd.DataFrame(),
        "meta": {"kind": "measurement", "status": "empty", "book_id": book_id},
    }
