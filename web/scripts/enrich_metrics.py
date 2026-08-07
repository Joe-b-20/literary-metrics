#!/usr/bin/env python3
"""Enrich existing web book packs with the full metric series (no full re-export)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
BOOKS = ROOT / "web" / "public" / "data" / "books"


def to_num(x):
    try:
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return None
        v = float(x)
        if np.isnan(v) or np.isinf(v):
            return None
        return v
    except Exception:
        return None


def sanitize(obj):
    if isinstance(obj, float):
        if np.isnan(obj) or np.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    return obj


def ch_label(chapter_id, index: int) -> str:
    m = re.search(r"ch_(\d+)", str(chapter_id or ""))
    if m:
        return f"Ch {int(m.group(1)) + 1}"
    if str(chapter_id) in ("nan", "None", ""):
        return "Front"
    return f"Ch {index + 1}"


def records(df: pd.DataFrame, cols: list[str] | None = None, limit: int | None = None):
    if cols:
        keep = [c for c in cols if c in df.columns]
        df = df[keep]
    if limit:
        df = df.head(limit)
    if df.empty:
        return []
    return json.loads(df.to_json(orient="records"))


def downsample(df: pd.DataFrame, n: int = 200) -> pd.DataFrame:
    if len(df) <= n:
        return df
    step = max(1, len(df) // n)
    return df.iloc[::step]


def chapter_index_map(series) -> dict:
    """Stable chapter_id → fallback index for label generation."""
    ids = list(dict.fromkeys(series.tolist())) if series is not None else []
    return {cid: i for i, cid in enumerate(ids)}


def build_metrics(book_dir: Path) -> dict:
    analysis = book_dir / "analysis"
    metrics: dict = {}

    # Chapter lengths / mechanical
    mech = analysis / "mechanical_chapter.parquet"
    if mech.exists():
        df = pd.read_parquet(mech)
        rows = []
        for _, r in df.iterrows():
            rows.append(
                {
                    "chapter": ch_label(r.get("chapter_id"), len(rows)),
                    "chapter_id": r.get("chapter_id"),
                    "position": to_num(r.get("position")),
                    "n_words": to_num(r.get("n_words")),
                    "n_sentences": to_num(r.get("n_sentences")),
                    "avg_sentence_words": to_num(r.get("avg_sentence_words")),
                    "dialogue_proportion": to_num(r.get("dialogue_proportion")),
                    "scene_breaks": to_num(r.get("scene_breaks")),
                }
            )
        metrics["chapter_lengths"] = rows

    # Dialogue by chapter
    dial = analysis / "dialogue_chapter.parquet"
    if dial.exists():
        df = pd.read_parquet(dial)
        rows = []
        for _, r in df.iterrows():
            rows.append(
                {
                    "chapter": ch_label(r.get("chapter_id"), len(rows)),
                    "position": to_num(r.get("position")),
                    "dialogue_word_ratio": to_num(r.get("dialogue_word_ratio")),
                    "dialogue_sentence_ratio": to_num(r.get("dialogue_sentence_ratio")),
                    "quotation_density_per_1k_words": to_num(r.get("quotation_density_per_1k_words")),
                    "avg_turn_length_words": to_num(r.get("avg_turn_length_words")),
                }
            )
        metrics["dialogue"] = rows

    # Sentiment by chapter
    sent = analysis / "sentiment_chapter.parquet"
    if sent.exists():
        df = pd.read_parquet(sent)
        rows = []
        for _, r in df.iterrows():
            rows.append(
                {
                    "chapter": ch_label(r.get("chapter_id"), len(rows)),
                    "pos": to_num(r.get("pos")),
                    "neu": to_num(r.get("neu")),
                    "neg": to_num(r.get("neg")),
                    "compound": to_num(r.get("compound")),
                }
            )
        metrics["sentiment_chapter"] = rows

    # Sentiment trajectory slim
    st = analysis / "sentiment_trajectory.parquet"
    if st.exists():
        df = downsample(pd.read_parquet(st), 220)
        cols = [c for c in ["position", "compound", "compound_smoothed", "pos", "neg"] if c in df.columns]
        metrics["sentiment_trajectory"] = records(df, cols)

    # Emotional volatility / entropy from emotions chapter + book summary
    emo_ch = analysis / "emotions_chapter.parquet"
    if emo_ch.exists():
        df = pd.read_parquet(emo_ch)
        rows = []
        for _, r in df.iterrows():
            rows.append(
                {
                    "chapter": ch_label(r.get("chapter_id"), len(rows)),
                    "intensity": to_num(r.get("intensity")),
                    "emotion_entropy": to_num(r.get("emotion_entropy")),
                    "anger": to_num(r.get("anger")),
                    "fear": to_num(r.get("fear")),
                    "joy": to_num(r.get("joy")),
                    "sadness": to_num(r.get("sadness")),
                    "disgust": to_num(r.get("disgust")),
                    "surprise": to_num(r.get("surprise")),
                    "neutral": to_num(r.get("neutral")),
                }
            )
        metrics["emotional_dynamics"] = rows

    emo_sum = analysis / "emotions_book_summary.parquet"
    if emo_sum.exists():
        rows = records(pd.read_parquet(emo_sum))
        if rows:
            metrics["emotion_summary"] = rows[0]

    # Lexical diversity (book-level + markers)
    lex = analysis / "lexical_diversity.parquet"
    if lex.exists():
        rows = records(pd.read_parquet(lex))
        if rows:
            metrics["lexical_diversity"] = rows[0]

    markers = analysis / "lexical_style_markers.parquet"
    if markers.exists():
        metrics["lexical_style_markers"] = records(pd.read_parquet(markers))

    keywords = analysis / "lexical_keywords.parquet"
    if keywords.exists():
        df = pd.read_parquet(keywords)
        metrics["keywords"] = records(df.head(20))

    # Syntax complexity trajectory (downsampled)
    syn = analysis / "syntax.parquet"
    if syn.exists():
        df = downsample(pd.read_parquet(syn), 180)
        cols = [c for c in ["position", "dep_tree_depth_mean", "clause_density", "clause_count"] if c in df.columns]
        metrics["syntax_trajectory"] = records(df, cols)

    pos_ch = analysis / "pos_chapter.parquet"
    if pos_ch.exists():
        df = pd.read_parquet(pos_ch)
        rows = []
        for _, r in df.iterrows():
            rows.append(
                {
                    "chapter": ch_label(r.get("chapter_id"), len(rows)),
                    "position": to_num(r.get("position")),
                    "noun_density": to_num(r.get("noun_density")),
                    "verb_density": to_num(r.get("verb_density")),
                    "adj_density": to_num(r.get("adj_density")),
                    "clause_density": to_num(r.get("clause_density")),
                    "dep_tree_depth_mean": to_num(r.get("dep_tree_depth_mean")),
                    "fragment_rate": to_num(r.get("fragment_rate")),
                    "passive_rate": to_num(r.get("passive_rate")),
                }
            )
        metrics["syntax_chapter"] = rows

    # Readability
    read = analysis / "readability_chapter.parquet"
    if read.exists():
        df = pd.read_parquet(read)
        rows = []
        for _, r in df.iterrows():
            rows.append(
                {
                    "chapter": ch_label(r.get("chapter_id"), len(rows)),
                    "flesch_reading_ease": to_num(r.get("flesch_reading_ease")),
                    "flesch_kincaid_grade": to_num(r.get("flesch_kincaid_grade")),
                    "gunning_fog": to_num(r.get("gunning_fog")),
                    "avg_words_per_sentence": to_num(r.get("avg_words_per_sentence")),
                    "complex_word_ratio": to_num(r.get("complex_word_ratio")),
                }
            )
        metrics["readability"] = rows

    # Entities
    cent = analysis / "entities_centrality.parquet"
    if cent.exists():
        df = pd.read_parquet(cent).sort_values("frequency", ascending=False).head(15)
        metrics["entities_top"] = records(
            df,
            [
                "canonical_name",
                "frequency",
                "degree",
                "degree_centrality",
                "betweenness_centrality",
                "weighted_degree",
            ],
        )

    timeline = analysis / "entities_chapter_timeline.parquet"
    if not timeline.exists():
        timeline = analysis / "entities_timeline.parquet"
    if timeline.exists():
        df = pd.read_parquet(timeline)
        # top entities by total mentions
        if "canonical_name" in df.columns and "mention_count" in df.columns:
            top_names = (
                df.groupby("canonical_name")["mention_count"].sum().sort_values(ascending=False).head(8).index.tolist()
            )
            slim = df[df["canonical_name"].isin(top_names)].copy()
            ch_map = chapter_index_map(slim["chapter_id"]) if "chapter_id" in slim.columns else {}
            rows = []
            for _, r in slim.iterrows():
                cid = r.get("chapter_id")
                rows.append(
                    {
                        "entity": r.get("canonical_name"),
                        "chapter": ch_label(cid, ch_map.get(cid, 0)),
                        "chapter_id": cid,
                        "mentions": to_num(r.get("mention_count")),
                        "label": r.get("label"),
                    }
                )
            metrics["entity_timeline"] = rows

    co = analysis / "entities_cooccurrence.parquet"
    if co.exists():
        df = pd.read_parquet(co).sort_values("cooccurrence_count", ascending=False).head(20)
        metrics["entity_cooccurrence"] = records(
            df, ["name_a", "name_b", "cooccurrence_count", "scope"]
        )

    # Topics
    tmeta = analysis / "topics_meta.json"
    topic_labels: dict[str, str] = {}
    if tmeta.exists():
        meta = json.loads(tmeta.read_text())
        for t in meta.get("topics") or []:
            tid = t.get("topic_id", t.get("id"))
            label = t.get("label") or t.get("name")
            if tid is not None and label:
                # shorten label
                short = str(label)
                if "_" in short:
                    parts = short.split("_")[1:4]
                    short = " ".join(parts) if parts else short
                topic_labels[str(tid)] = short[:40]
        metrics["topic_labels"] = topic_labels

    prev = analysis / "topics_prevalence_by_chapter.parquet"
    if prev.exists():
        df = pd.read_parquet(prev)
        # top topics overall
        if "topic_id" in df.columns and "count" in df.columns:
            top_topics = (
                df[df["topic_id"] >= 0]
                .groupby("topic_id")["count"]
                .sum()
                .sort_values(ascending=False)
                .head(8)
                .index.tolist()
            )
            slim = df[df["topic_id"].isin(top_topics)].copy()
            ch_map = chapter_index_map(slim["chapter_id"]) if "chapter_id" in slim.columns else {}
            rows = []
            for _, r in slim.iterrows():
                tid = r.get("topic_id")
                cid = r.get("chapter_id")
                rows.append(
                    {
                        "chapter": ch_label(cid, ch_map.get(cid, 0)),
                        "topic_id": int(tid) if pd.notna(tid) else None,
                        "topic": topic_labels.get(str(int(tid)) if pd.notna(tid) else "", f"topic {tid}"),
                        "count": to_num(r.get("count")),
                        "share": to_num(r.get("share")),
                    }
                )
            metrics["topics_by_chapter"] = rows
            # book-level prevalence
            book_prev = (
                df[df["topic_id"] >= 0]
                .groupby("topic_id")["count"]
                .sum()
                .sort_values(ascending=False)
                .head(12)
            )
            metrics["topic_prevalence"] = [
                {
                    "topic_id": int(tid),
                    "topic": topic_labels.get(str(int(tid)), f"topic {tid}"),
                    "count": int(cnt),
                }
                for tid, cnt in book_prev.items()
            ]

    # Pacing trajectory slim
    pace = analysis / "pacing.parquet"
    if pace.exists():
        df = pd.read_parquet(pace)
        cols = [c for c in df.columns if c in ("position", "pacing_score", "pacing_smoothed", "pacing_acceleration", "dialogue_density")]
        if not cols and "position" in df.columns:
            # pick numeric score-like cols
            num = [c for c in df.columns if df[c].dtype.kind in "fc" and c != "position"][:3]
            cols = ["position"] + num
        metrics["pacing_trajectory"] = records(downsample(df, 220), cols)

    # Cognitive texture components
    cog = analysis / "cognitive_texture.json"
    if cog.exists():
        data = json.loads(cog.read_text())
        comps = []
        for c in data.get("components") or []:
            comps.append(
                {
                    "component": c.get("component"),
                    "available": c.get("available"),
                    "normalized_value": to_num(c.get("normalized_value")),
                    "raw_value": to_num(c.get("raw_value")),
                    "definition": c.get("definition"),
                    "weight_used": to_num(c.get("weight_used")),
                }
            )
        metrics["cognitive_components"] = comps
        metrics["cognitive_composite"] = to_num(data.get("composite"))

    # Length distributions from mechanical sentences if available
    mech_s = analysis / "mechanical.parquet"
    if mech_s.exists():
        df = pd.read_parquet(mech_s)
        length_col = None
        for c in ("n_words", "n_tokens", "word_count", "sentence_words"):
            if c in df.columns:
                length_col = c
                break
        if length_col:
            vals = pd.to_numeric(df[length_col], errors="coerce").dropna()
            if len(vals):
                bins = min(20, max(8, int(vals.quantile(0.95) // 2) or 10))
                hist, edges = np.histogram(vals.clip(upper=vals.quantile(0.98)), bins=bins)
                metrics["sentence_length_distribution"] = [
                    {"bin": f"{int(edges[i])}-{int(edges[i+1])}", "count": int(hist[i])}
                    for i in range(len(hist))
                ]

    return metrics


def main() -> None:
    books_root = OUT / "books"
    n = 0
    for pack_path in sorted(BOOKS.glob("*.json")):
        bid = pack_path.stem
        book_dir = books_root / bid
        if not book_dir.exists():
            continue
        pack = json.loads(pack_path.read_text())
        pack["metrics"] = build_metrics(book_dir)
        pack_path.write_text(json.dumps(sanitize(pack), allow_nan=False))
        n += 1
        print("enriched", pack.get("title") or bid, "metrics", len(pack["metrics"]))
    print(f"DONE {n} books")


if __name__ == "__main__":
    main()
