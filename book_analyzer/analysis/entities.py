"""Named-entity recognition and conservative character/entity analysis.

Uses spaCy NER. Alias resolution is conservative and never silently merges
uncertain identities. Confidence and limitations are recorded.
"""

from __future__ import annotations

import logging
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from book_analyzer.analysis._common import normalize_units, tokenize_words
from book_analyzer.analysis._provenance import package_versions

logger = logging.getLogger(__name__)

TITLE_PREFIXES = frozenset(
    "mr mrs ms miss dr sir lady lord professor prof captain captainess king queen "
    "prince princess duke duchess colonel general father mother brother sister".split()
)

LIMITATIONS = (
    "NER is model-dependent and error-prone on literary text (nicknames, "
    "archaic forms, allegory). Alias merges are conservative and may under-merge. "
    "Entity-associated sentiment uses nearby sentence sentiment when provided and "
    "should not be read as character psychology."
)


def analyze_entities(
    sentences: Sequence[Any] | None = None,
    *,
    book_id: str | None = None,
    nlp: Any | None = None,
    spacy_model: str = "en_core_web_sm",
    model_name: str | None = None,
    sentiment: pd.DataFrame | Mapping[str, Any] | None = None,
    emotion: pd.DataFrame | Mapping[str, Any] | None = None,
    max_sentence_chars: int = 5000,
) -> dict[str, Any]:
    """Extract entities, resolve aliases conservatively, and build networks.

    Returns keys ``sentence`` (mentions), ``entities``, ``cooccurrence``,
    ``timeline``, ``book``, and ``meta``. Alias merges are never silent for
    uncertain identities.
    """
    units = normalize_units(sentences or [])
    if not units:
        return _empty(book_id)

    resolved_model = model_name or spacy_model
    nlp_obj, parser_meta, err = _ensure_nlp(nlp, resolved_model)
    if nlp_obj is None:
        empty = _empty(book_id)
        empty["meta"] = {
            "kind": "measurement",
            "status": "unavailable",
            "book_id": book_id,
            "reason": err,
            "limitations": LIMITATIONS,
            "confidence": "none",
        }
        return empty

    mentions: list[dict[str, Any]] = []
    for u in units:
        try:
            text = u.text or ""
            if not text.strip():
                continue
            truncated = False
            if len(text) > max_sentence_chars:
                text = text[:max_sentence_chars]
                truncated = True
            doc = nlp_obj(text)
            for ent in doc.ents:
                mentions.append(
                    {
                        "sentence_id": u.sentence_id,
                        "paragraph_id": u.paragraph_id,
                        "chapter_id": u.chapter_id,
                        "position": u.position,
                        "text": ent.text,
                        "label": ent.label_,
                        "start_char": ent.start_char,
                        "end_char": ent.end_char,
                        "truncated_sentence": truncated,
                        "kind": "measurement",
                    }
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("NER failed for %s: %s", u.sentence_id, exc)

    mentions_df = pd.DataFrame(mentions)
    if mentions_df.empty:
        book = pd.DataFrame(
            [{"book_id": book_id, "n_entities": 0, "n_mentions": 0, "kind": "measurement"}]
        )
        return {
            "sentence": mentions_df,
            "mentions": mentions_df,
            "entities": pd.DataFrame(),
            "aliases": pd.DataFrame(),
            "timeline": pd.DataFrame(),
            "chapter_timeline": pd.DataFrame(),
            "cooccurrence": pd.DataFrame(),
            "centrality": pd.DataFrame(),
            "entity_sentiment": pd.DataFrame(),
            "book": book,
            "meta": {
                "kind": "measurement",
                "status": "ok",
                "book_id": book_id,
                "parser": parser_meta,
                "model_name": resolved_model,
                "model_revision": parser_meta.get("model_version"),
                "device": "cpu",
                "package_versions": package_versions(["spacy"]),
                "limitations": LIMITATIONS,
                "confidence": "n/a",
            },
        }

    entities_df, aliases_df, mentions_df = _resolve_aliases(mentions_df)
    timeline = _chapter_timeline(mentions_df, entities_df)
    cooc = _cooccurrence(mentions_df, entities_df)
    centrality = _centrality(cooc, entities_df)
    ent_sent = _entity_sentiment(mentions_df, entities_df, sentiment, emotion)
    if not ent_sent.empty and "compound_mean" in ent_sent.columns:
        entities_df = entities_df.merge(
            ent_sent[
                [
                    c
                    for c in ("entity_id", "compound_mean", "compound_std", "compound_count")
                    if c in ent_sent.columns
                ]
            ],
            on="entity_id",
            how="left",
        )

    n_words = sum(len(tokenize_words(u.text or "")) for u in units) or 1
    book = pd.DataFrame(
        [
            {
                "book_id": book_id,
                "n_mentions": int(len(mentions_df)),
                "n_entities": int(len(entities_df)),
                "entities_per_1k_words": len(entities_df) / n_words * 1000.0,
                "person_count": int((entities_df["label"] == "PERSON").sum())
                if "label" in entities_df
                else 0,
                "gpe_count": int((entities_df["label"] == "GPE").sum())
                if "label" in entities_df
                else 0,
                "kind": "measurement",
            }
        ]
    )

    return {
        "sentence": mentions_df,
        "mentions": mentions_df,
        "entities": entities_df,
        "aliases": aliases_df,
        "timeline": timeline,
        "chapter_timeline": timeline,
        "cooccurrence": cooc,
        "centrality": centrality,
        "entity_sentiment": ent_sent,
        "book": book,
        "meta": {
            "kind": "measurement",
            "status": "ok",
            "book_id": book_id,
            "parser": parser_meta,
            "spacy_model": resolved_model,
            "model_name": resolved_model,
            "model_revision": parser_meta.get("model_version"),
            "device": "cpu",
            "package_versions": package_versions(["spacy"]),
            "max_sentence_chars": max_sentence_chars,
            "limitations": LIMITATIONS,
            "confidence": (
                "high for exact surface matches; moderate for title-stripped forms; "
                "low for unambiguous surname-only merges; uncertain identities unmerged"
            ),
            "alias_policy": (
                "Aliases merge only high-confidence variants: exact casefold, "
                "title+name, and unambiguous surname matches when a single PERSON "
                "candidate exists. Uncertain identities are left unmerged."
            ),
        },
    }


def compute_entities(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return analyze_entities(*args, **kwargs)


def _ensure_nlp(nlp: Any | None, model_name: str) -> tuple[Any | None, dict[str, Any], str | None]:
    try:
        import spacy
    except ImportError:
        return None, {}, "spaCy is not installed."
    meta = {"spacy_version": getattr(spacy, "__version__", "unknown"), "model_name": model_name}
    if nlp is not None:
        if hasattr(nlp, "meta"):
            meta["model_name"] = nlp.meta.get("name", model_name)
            meta["model_version"] = nlp.meta.get("version")
        return nlp, meta, None
    try:
        nlp_obj = spacy.load(model_name)
        meta["model_version"] = nlp_obj.meta.get("version")
        return nlp_obj, meta, None
    except Exception as exc:  # noqa: BLE001
        return None, meta, f"Could not load spaCy model '{model_name}': {exc}"


def _normalize_name(text: str) -> str:
    t = re.sub(r"\s+", " ", (text or "").strip())
    return t


def _name_key(text: str) -> str:
    return _normalize_name(text).casefold()


def _resolve_aliases(
    mentions_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Conservative alias clustering for PERSON entities; others keyed by exact surface.

    Returns ``(entities_df, aliases_df, mentions_with_entity_id)``.
    """
    # Build candidate strings per label
    surface_counts: Counter[tuple[str, str]] = Counter()
    for _, row in mentions_df.iterrows():
        surface_counts[(_name_key(row["text"]), row["label"])] += 1

    # PERSON alias map
    person_surfaces = sorted(
        [s for (s, lab), _ in surface_counts.items() if lab == "PERSON"],
        key=len,
        reverse=True,
    )
    canonical: dict[str, str] = {}
    alias_rows: list[dict[str, Any]] = []
    confidence_map: dict[str, str] = {}

    for surf in person_surfaces:
        if surf in canonical:
            continue
        # Prefer longest form as canonical
        canonical[surf] = surf
        confidence_map[surf] = "high"
        parts = surf.split()
        # Title stripping
        if parts and parts[0].casefold().rstrip(".") in TITLE_PREFIXES and len(parts) >= 2:
            rest = " ".join(parts[1:])
            if rest not in canonical:
                canonical[rest] = surf
                confidence_map[rest] = "moderate"
                alias_rows.append(
                    {
                        "alias": rest,
                        "canonical": surf,
                        "label": "PERSON",
                        "confidence": "moderate",
                        "method": "title_strip",
                        "kind": "measurement",
                    }
                )
        # Surname-only: merge only if unambiguous
        if len(parts) >= 2:
            surname = parts[-1]
            candidates = [
                s for s in person_surfaces if s.endswith(" " + surname) or s == surname
            ]
            # Unambiguous if exactly one multi-token candidate shares surname
            multi = [s for s in candidates if " " in s]
            if len(multi) == 1 and surname not in canonical:
                canonical[surname] = multi[0]
                confidence_map[surname] = "low"
                alias_rows.append(
                    {
                        "alias": surname,
                        "canonical": multi[0],
                        "label": "PERSON",
                        "confidence": "low",
                        "method": "unambiguous_surname",
                        "kind": "measurement",
                    }
                )

    # Assign entity_id for all mentions
    entity_records: dict[tuple[str, str], dict[str, Any]] = {}
    mention_entity_ids = []

    for _, row in mentions_df.iterrows():
        key = _name_key(row["text"])
        label = row["label"]
        if label == "PERSON":
            canon = canonical.get(key, key)
            conf = confidence_map.get(key, "high" if canon == key else "moderate")
        else:
            canon = key
            conf = "high"
        eid = f"{label}:{canon}"
        mention_entity_ids.append(eid)
        rec = entity_records.get((eid, label))
        if rec is None:
            entity_records[(eid, label)] = {
                "entity_id": eid,
                "canonical_name": canon,
                "label": label,
                "frequency": 1,
                "first_position": row["position"],
                "last_position": row["position"],
                "first_sentence_id": row["sentence_id"],
                "last_sentence_id": row["sentence_id"],
                "alias_confidence": conf,
                "kind": "measurement",
            }
        else:
            rec["frequency"] += 1
            if row["position"] is not None:
                if rec["first_position"] is None or row["position"] < rec["first_position"]:
                    rec["first_position"] = row["position"]
                    rec["first_sentence_id"] = row["sentence_id"]
                if rec["last_position"] is None or row["position"] > rec["last_position"]:
                    rec["last_position"] = row["position"]
                    rec["last_sentence_id"] = row["sentence_id"]

    mentions_out = mentions_df.copy()
    mentions_out["entity_id"] = mention_entity_ids
    entities_df = pd.DataFrame(list(entity_records.values()))
    if not entities_df.empty:
        entities_df = entities_df.sort_values("frequency", ascending=False).reset_index(drop=True)
    aliases_df = pd.DataFrame(alias_rows)
    return entities_df, aliases_df, mentions_out


def _chapter_timeline(mentions_df: pd.DataFrame, entities_df: pd.DataFrame) -> pd.DataFrame:
    if mentions_df.empty or "entity_id" not in mentions_df.columns:
        return pd.DataFrame()
    g = (
        mentions_df.groupby(["entity_id", "chapter_id"], dropna=False)
        .size()
        .reset_index(name="mention_count")
    )
    if not entities_df.empty:
        g = g.merge(
            entities_df[["entity_id", "canonical_name", "label"]],
            on="entity_id",
            how="left",
        )
    g["kind"] = "measurement"
    return g


def _cooccurrence(
    mentions_df: pd.DataFrame,
    entities_df: pd.DataFrame,
) -> pd.DataFrame:
    """Entity pairs co-occurring in the same sentence."""
    if mentions_df.empty or "entity_id" not in mentions_df.columns:
        return pd.DataFrame()
    pair_counts: Counter[tuple[str, str]] = Counter()
    for _sid, g in mentions_df.groupby("sentence_id"):
        ids = sorted(set(g["entity_id"].tolist()))
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                pair_counts[(ids[i], ids[j])] += 1
    rows = []
    name_map = {}
    if not entities_df.empty:
        name_map = dict(zip(entities_df["entity_id"], entities_df["canonical_name"]))
    for (a, b), c in pair_counts.most_common():
        rows.append(
            {
                "entity_id_a": a,
                "entity_id_b": b,
                "name_a": name_map.get(a, a),
                "name_b": name_map.get(b, b),
                "cooccurrence_count": int(c),
                "scope": "sentence",
                "kind": "measurement",
            }
        )
    return pd.DataFrame(rows)


def _centrality(cooc: pd.DataFrame, entities_df: pd.DataFrame) -> pd.DataFrame:
    """Degree / betweenness / eigenvector centrality via networkx when available."""
    if cooc.empty:
        if entities_df.empty:
            return pd.DataFrame()
        return entities_df[["entity_id", "canonical_name", "frequency"]].assign(
            degree_centrality=0.0,
            weighted_degree=0.0,
            betweenness_centrality=0.0,
            eigenvector_centrality=0.0,
            kind="measurement",
        )

    try:
        import networkx as nx

        G = nx.Graph()
        for _, row in cooc.iterrows():
            G.add_edge(
                row["entity_id_a"],
                row["entity_id_b"],
                weight=float(row["cooccurrence_count"]),
            )
        degree = nx.degree_centrality(G)
        try:
            betweenness = nx.betweenness_centrality(G, weight="weight")
        except Exception:  # noqa: BLE001
            betweenness = {n: 0.0 for n in G.nodes}
        try:
            eigen = nx.eigenvector_centrality_numpy(G, weight="weight")
        except Exception:  # noqa: BLE001
            eigen = {n: 0.0 for n in G.nodes}
        weighted = {n: float(G.degree(n, weight="weight")) for n in G.nodes}
        name_map = {}
        freq_map = {}
        if not entities_df.empty:
            name_map = dict(zip(entities_df["entity_id"], entities_df["canonical_name"]))
            freq_map = dict(zip(entities_df["entity_id"], entities_df["frequency"]))
        rows = []
        for eid in set(list(G.nodes)) | set(name_map):
            rows.append(
                {
                    "entity_id": eid,
                    "canonical_name": name_map.get(eid, eid),
                    "frequency": freq_map.get(eid, 0),
                    "degree": int(G.degree(eid)) if eid in G else 0,
                    "degree_centrality": float(degree.get(eid, 0.0)),
                    "betweenness_centrality": float(betweenness.get(eid, 0.0)),
                    "eigenvector_centrality": float(eigen.get(eid, 0.0)),
                    "weighted_degree": float(weighted.get(eid, 0.0)),
                    "kind": "measurement",
                }
            )
        return (
            pd.DataFrame(rows)
            .sort_values("weighted_degree", ascending=False)
            .reset_index(drop=True)
        )
    except ImportError:
        logger.warning("networkx not installed; using weighted-degree fallback for centrality")

    weights: dict[str, float] = defaultdict(float)
    degree_c: dict[str, int] = defaultdict(int)
    for _, row in cooc.iterrows():
        a, b, c = row["entity_id_a"], row["entity_id_b"], row["cooccurrence_count"]
        weights[a] += c
        weights[b] += c
        degree_c[a] += 1
        degree_c[b] += 1
    n = max(len(set(list(weights.keys()))), 1)
    rows = []
    name_map = {}
    freq_map = {}
    if not entities_df.empty:
        name_map = dict(zip(entities_df["entity_id"], entities_df["canonical_name"]))
        freq_map = dict(zip(entities_df["entity_id"], entities_df["frequency"]))
    nodes = set(weights) | set(name_map)
    for eid in nodes:
        rows.append(
            {
                "entity_id": eid,
                "canonical_name": name_map.get(eid, eid),
                "frequency": freq_map.get(eid, 0),
                "degree": int(degree_c.get(eid, 0)),
                "degree_centrality": degree_c.get(eid, 0) / max(n - 1, 1),
                "betweenness_centrality": 0.0,
                "eigenvector_centrality": 0.0,
                "weighted_degree": float(weights.get(eid, 0.0)),
                "kind": "measurement",
            }
        )
    return pd.DataFrame(rows).sort_values("weighted_degree", ascending=False).reset_index(drop=True)


def _entity_sentiment(
    mentions_df: pd.DataFrame,
    entities_df: pd.DataFrame,
    sentiment: Any,
    emotion: Any,
) -> pd.DataFrame:
    sent_df = _as_sent(sentiment)
    emo_df = _as_sent(emotion)
    if mentions_df.empty or "entity_id" not in mentions_df.columns:
        return pd.DataFrame()
    m = mentions_df[["entity_id", "sentence_id"]].copy()
    if not sent_df.empty and "sentence_id" in sent_df.columns and "compound" in sent_df.columns:
        m = m.merge(sent_df[["sentence_id", "compound"]], on="sentence_id", how="left")
    if not emo_df.empty and "sentence_id" in emo_df.columns:
        cols = ["sentence_id"]
        if "intensity" in emo_df.columns:
            cols.append("intensity")
        if "dominant_emotion" in emo_df.columns:
            cols.append("dominant_emotion")
        m = m.merge(emo_df[cols].drop_duplicates("sentence_id"), on="sentence_id", how="left")
    if "compound" not in m.columns and "intensity" not in m.columns:
        return pd.DataFrame()
    agg: dict[str, Any] = {}
    if "compound" in m.columns:
        # Avoid NaN std on single-observation groups becoming misleading.
        agg["compound"] = ["mean", "std", "count"]
    if "intensity" in m.columns:
        agg["intensity"] = ["mean", "std"]
    if not agg:
        return pd.DataFrame()
    grouped = m.groupby("entity_id").agg(agg)
    grouped.columns = ["_".join(c).strip("_") for c in grouped.columns.to_flat_index()]
    grouped = grouped.reset_index()
    for col in grouped.columns:
        if col.endswith("_std"):
            grouped[col] = grouped[col].fillna(0.0)
    if not entities_df.empty:
        grouped = grouped.merge(
            entities_df[["entity_id", "canonical_name", "label"]],
            on="entity_id",
            how="left",
        )
    # Dominant emotion mode
    if "dominant_emotion" in m.columns:
        modes = (
            m.dropna(subset=["dominant_emotion"])
            .groupby("entity_id")["dominant_emotion"]
            .agg(lambda s: s.mode().iloc[0] if not s.mode().empty else None)
            .reset_index(name="dominant_emotion_mode")
        )
        grouped = grouped.merge(modes, on="entity_id", how="left")
    grouped["kind"] = "measurement"
    grouped["limitation"] = (
        "Associated sentiment/emotion is from co-occurring sentences, not speaker intent."
    )
    return grouped


def _as_sent(obj: Any) -> pd.DataFrame:
    if obj is None:
        return pd.DataFrame()
    if isinstance(obj, pd.DataFrame):
        return obj
    if isinstance(obj, Mapping) and "sentence" in obj:
        s = obj["sentence"]
        return s if isinstance(s, pd.DataFrame) else pd.DataFrame()
    return pd.DataFrame()


def _empty(book_id: str | None) -> dict[str, Any]:
    empty_df = pd.DataFrame()
    book = pd.DataFrame(
        [{"book_id": book_id, "n_entities": 0, "n_mentions": 0, "kind": "measurement"}]
    )
    return {
        "sentence": empty_df,
        "mentions": empty_df,
        "entities": empty_df,
        "aliases": empty_df,
        "timeline": empty_df,
        "chapter_timeline": empty_df,
        "cooccurrence": empty_df,
        "centrality": empty_df,
        "entity_sentiment": empty_df,
        "book": book,
        "meta": {
            "kind": "measurement",
            "status": "empty",
            "book_id": book_id,
            "limitations": LIMITATIONS,
            "confidence": "n/a",
        },
    }
