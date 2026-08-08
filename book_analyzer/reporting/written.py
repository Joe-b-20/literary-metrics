"""Deterministic evidence-grounded written reports.

Uses structured findings only. Never invents plot events or authorial intent.
Falls back to template synthesis when no local LLM is available (default).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from book_analyzer.reporting._util import (
    as_dataframe,
    as_records,
    coalesce_data,
    deep_get,
    first_present,
    safe_float,
    stringify_metadata,
    truncate_text,
    unavailable_note,
    write_json,
)

CAUTION = {
    "measure": "The measurements show",
    "associate": "This passage is associated with",
    "pattern": "The detected pattern suggests",
    "consistent": "This is consistent with",
    "limited": "The evidence is limited because",
}


@dataclass
class WrittenSection:
    key: str
    title: str
    paragraphs: list[str] = field(default_factory=list)
    bullets: list[str] = field(default_factory=list)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    available: bool = True


@dataclass
class WrittenReport:
    book_id: str
    title: str
    sections: list[WrittenSection]
    generation_mode: str = "deterministic"
    schema_version: str = "1.0.0"

    def to_markdown(self) -> str:
        lines = [f"# {self.title}", "", f"*Generation mode: {self.generation_mode}*", ""]
        for section in self.sections:
            lines.append(f"## {section.title}")
            lines.append("")
            if not section.available and not section.paragraphs:
                lines.append(f"*{unavailable_note(section.title)}*")
                lines.append("")
                continue
            for para in section.paragraphs:
                lines.append(para)
                lines.append("")
            for bullet in section.bullets:
                lines.append(f"- {bullet}")
            if section.bullets:
                lines.append("")
            if section.evidence:
                lines.append("**Evidence**")
                lines.append("")
                for ev in section.evidence:
                    ref = ev.get("passage_id") or ev.get("sentence_id") or ev.get("chapter_id") or "n/a"
                    metric = ev.get("metric") or "metric"
                    excerpt = truncate_text(ev.get("text") or ev.get("excerpt"), 180)
                    lines.append(f"- `{metric}` @ `{ref}`: {excerpt}")
                lines.append("")
        return "\n".join(lines).rstrip() + "\n"

    def to_dict(self) -> dict[str, Any]:
        return {
            "book_id": self.book_id,
            "title": self.title,
            "generation_mode": self.generation_mode,
            "schema_version": self.schema_version,
            "sections": [
                {
                    "key": s.key,
                    "title": s.title,
                    "available": s.available,
                    "paragraphs": s.paragraphs,
                    "bullets": s.bullets,
                    "evidence": s.evidence,
                }
                for s in self.sections
            ],
        }


def generate_written_report(
    findings: Mapping[str, Any] | None = None,
    *,
    metadata: Mapping[str, Any] | None = None,
    book_profile: Mapping[str, Any] | None = None,
    corpus_context: Mapping[str, Any] | None = None,
    tables: Mapping[str, Any] | None = None,
    topics_meta: Mapping[str, Any] | None = None,
    llm_client: Any | None = None,
) -> WrittenReport:
    """Build a written report from structured findings.

    Parameters
    ----------
    findings:
        Primary findings blob (often ``analysis/findings.json``).
    metadata:
        Book metadata dict. Fields may be plain scalars or the EPUB
        ``{"normalized": ..., "original": ...}`` MetadataValue shape; both are
        unwrapped for display via :func:`stringify_metadata`.
    book_profile:
        Aggregated book profile / fingerprint.
    corpus_context:
        Optional cross-book comparison snippets for distinctive features.
    tables:
        Optional mapping of metric table name → DataFrame/records. In addition
        to ``analysis/*.parquet`` tables, callers should include ``chapters``
        and ``sentences`` (from ``text/chapters.parquet`` / ``text/sentences.parquet``)
        so anatomy and evidence excerpts can be resolved.
    topics_meta:
        Optional ``analysis/topics_meta.json`` payload used to resolve topic
        labels/terms for the themes section.
    llm_client:
        Optional local LLM adapter. Must expose
        ``complete(prompt: str, evidence: list) -> str`` and must not call
        paid APIs. When absent or failing, deterministic text is used.
    """
    findings = dict(findings or {})
    metadata = dict(metadata or findings.get("metadata") or {})
    book_profile = dict(book_profile or findings.get("book_profile") or {})
    corpus_context = dict(corpus_context or findings.get("corpus_context") or {})
    tables = dict(tables or findings.get("tables") or {})
    topics_meta = dict(topics_meta or findings.get("topics_meta") or {})

    book_id = str(
        first_present(metadata, ("book_id", "id"), default=findings.get("book_id") or "unknown")
    )
    title = stringify_metadata(
        first_present(metadata, ("title", "book_title"), default=None), default=book_id
    )

    sentences = as_dataframe(coalesce_data(tables.get("sentences"), findings.get("sentences")))

    sections = [
        _section_identity(book_id, title, metadata, findings, book_profile, tables),
        _section_anatomy(findings, tables, book_profile),
        _section_emotional(findings, tables, sentences),
        _section_pacing(findings, tables, sentences),
        _section_themes(findings, tables, sentences, topics_meta),
        _section_syntax(findings, tables, book_profile),
        _section_entities(findings, tables),
        _section_cross_signal(findings, tables, sentences),
        _section_distinctive(findings, corpus_context, book_profile),
        _section_evidence(findings),
        _section_uncertainty(findings, metadata),
    ]

    mode = "deterministic"
    if llm_client is not None:
        try:
            sections = _optional_llm_polish(sections, findings, llm_client)
            mode = "hybrid_local_llm"
        except Exception:
            mode = "deterministic_fallback"

    return WrittenReport(book_id=book_id, title=title, sections=sections, generation_mode=mode)


def write_written_report(
    report: WrittenReport,
    output_dir: Path | str,
    *,
    basename: str = "written_report",
) -> dict[str, Path]:
    """Persist markdown + JSON written report artifacts."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / f"{basename}.md"
    json_path = output_dir / f"{basename}.json"
    md_path.write_text(report.to_markdown(), encoding="utf-8")
    write_json(json_path, report.to_dict())
    return {"markdown": md_path, "json": json_path}


# ---------------------------------------------------------------------------
# Section builders
# ---------------------------------------------------------------------------


def _lookup_text(sentences: Any, sentence_id: Any) -> str | None:
    """Look up a short excerpt for ``sentence_id`` from a sentences table, if available."""
    if sentences is None or sentence_id is None:
        return None
    if not hasattr(sentences, "empty") or sentences.empty or "sentence_id" not in sentences.columns:
        return None
    matches = sentences.loc[sentences["sentence_id"] == sentence_id]
    if matches.empty:
        return None
    row = matches.iloc[0]
    return row.get("text") or row.get("text_preserved") or row.get("text_normalized")


def _section_identity(
    book_id: str,
    title: str,
    metadata: Mapping[str, Any],
    findings: Mapping[str, Any],
    profile: Mapping[str, Any],
    tables: Mapping[str, Any] | None = None,
) -> WrittenSection:
    tables = tables or {}
    mechanical_book = as_dataframe(coalesce_data(tables.get("mechanical_book"), findings.get("mechanical_book")))
    mech_row = mechanical_book.iloc[0] if not mechanical_book.empty else {}

    author = stringify_metadata(
        first_present(metadata, ("author", "creator", "authors"), default=None), default="Unknown"
    )
    n_chars = first_present(metadata, ("char_count", "n_chars", "text_length"), default=None)
    if n_chars is None:
        n_chars = safe_float(mech_row.get("n_chars"))
    n_words = first_present(metadata, ("word_count", "n_words"), default=profile.get("n_words"))
    if n_words is None:
        n_words = safe_float(mech_row.get("n_words"))
    n_chapters = first_present(
        metadata, ("n_chapters", "chapter_count"), default=profile.get("n_chapters")
    )
    if n_chapters is None:
        n_chapters = deep_get(profile, "extraction_quality", "n_chapters")
    if n_chapters is None:
        n_chapters = safe_float(mech_row.get("n_chapters"))
    quality = _resolve_extraction_confidence(findings, metadata, profile)
    structure_status = deep_get(findings, "extraction_quality", "structure_status") or deep_get(
        profile, "extraction_quality", "structure_status"
    )
    chapter_claims_ok = structure_status not in {"failed_structure", "unavailable"}

    paragraphs = [
        (
            f"**{title}** (book id `{book_id}`) is attributed to {author}. "
            f"{CAUTION['measure']} a preserved text length of "
            f"{_fmt_num(n_chars)} characters"
            + (f" (~{_fmt_num(n_words)} words)" if n_words is not None else "")
            + (
                f" across {_fmt_num(n_chapters)} reconstructed chapters."
                if n_chapters is not None and chapter_claims_ok
                else (
                    ". Chapter structure is unavailable or degraded for this extraction."
                    if not chapter_claims_ok
                    else "."
                )
            )
        )
    ]
    bullets: list[str] = []
    lang = stringify_metadata(metadata.get("language") or metadata.get("detected_language"), default=None)
    if lang:
        bullets.append(f"Detected / declared language: `{lang}`.")
    if quality is not None:
        bullets.append(
            f"Extraction quality confidence recorded as `{quality}` "
            f"(see the extraction-quality report for boundary decisions)."
        )
    if structure_status:
        bullets.append(f"Chapter structure status: `{structure_status}`.")
    source = metadata.get("source_path") or metadata.get("epub_path")
    if source:
        # Filename only — never leak absolute local paths into reports.
        bullets.append(f"Source EPUB: `{Path(str(source)).name}`.")

    return WrittenSection(
        key="identity",
        title="Book identity",
        paragraphs=paragraphs,
        bullets=bullets,
    )


def _section_anatomy(
    findings: Mapping[str, Any],
    tables: Mapping[str, Any],
    profile: Mapping[str, Any],
) -> WrittenSection:
    chapters = as_dataframe(coalesce_data(tables.get("chapters"), findings.get("chapters")))
    dialogue = as_dataframe(coalesce_data(tables.get("dialogue"), findings.get("dialogue")))
    dialogue_book = as_dataframe(coalesce_data(tables.get("dialogue_book"), findings.get("dialogue_book")))
    mechanical_book = as_dataframe(coalesce_data(tables.get("mechanical_book"), findings.get("mechanical_book")))
    mechanical = as_dataframe(coalesce_data(tables.get("mechanical"), findings.get("mechanical")))

    bullets: list[str] = []
    paragraphs: list[str] = []
    available = True

    structure_status = deep_get(profile, "extraction_quality", "structure_status") or deep_get(
        findings, "extraction_quality", "structure_status"
    )
    if structure_status in {"failed_structure", "unavailable"}:
        paragraphs.append(
            f"Chapter-level anatomy is marked `{structure_status}`; "
            "chapter length claims are withheld because linkage/coverage failed the structure gate."
        )
        bullets.append(f"Chapter structure status: `{structure_status}`.")
        return WrittenSection(
            key="anatomy",
            title="Narrative anatomy",
            paragraphs=paragraphs,
            bullets=bullets,
            available=False,
        )

    if not chapters.empty:
        length_col = next(
            (c for c in ("n_words", "word_count", "n_chars", "char_count", "length") if c in chapters.columns),
            None,
        )
        lengths = None
        if length_col:
            lengths = chapters[length_col].dropna()
        elif "text" in chapters.columns:
            # Chapter table (text/chapters.parquet) carries raw text but no
            # precomputed length column; derive word counts on the fly.
            lengths = chapters["text"].fillna("").map(lambda t: len(str(t).split()))
            length_col = "n_words (derived from chapter text)"
        if lengths is not None and not lengths.empty:
            paragraphs.append(
                f"{CAUTION['measure']} chapter lengths ranging from "
                f"{_fmt_num(lengths.min())} to {_fmt_num(lengths.max())} "
                f"({length_col}), with a median of {_fmt_num(lengths.median())}."
            )
            bullets.append(f"Chapter count: {len(chapters)}.")

    if not paragraphs:
        n_ch = profile.get("n_chapters") or deep_get(profile, "extraction_quality", "n_chapters")
        if n_ch is not None:
            paragraphs.append(
                f"{CAUTION['measure']} {_fmt_num(n_ch)} chapters in the book profile."
            )

    if not dialogue.empty and "dialogue_density" in dialogue.columns:
        dens = dialogue["dialogue_density"].dropna()
        if not dens.empty:
            bullets.append(
                f"Mean dialogue density (`dialogue_density`): {_fmt_num(dens.mean(), 3)}."
            )
    elif not dialogue_book.empty:
        row = dialogue_book.iloc[0]
        prop_col = next(
            (c for c in ("dialogue_word_proportion", "dialogue_word_ratio") if c in dialogue_book.columns),
            None,
        )
        if prop_col and safe_float(row.get(prop_col)) is not None:
            bullets.append(
                f"Book-level dialogue word proportion (`{prop_col}`): {_fmt_num(row.get(prop_col), 3)}."
            )
    elif profile.get("dialogue_density") is not None:
        bullets.append(
            f"Book-level dialogue density: {_fmt_num(profile.get('dialogue_density'), 3)}."
        )

    if not mechanical_book.empty:
        row = mechanical_book.iloc[0]
        for metric in (
            "avg_sentence_words",
            "avg_paragraph_words",
            "avg_chapter_words",
            "n_sentences",
            "n_paragraphs",
            "n_words",
        ):
            if metric in mechanical_book.columns and safe_float(row.get(metric)) is not None:
                bullets.append(f"`{metric}` (book-level): {_fmt_num(row.get(metric), 2)}.")
    elif not mechanical.empty:
        for metric in ("mean_sentence_length", "mean_paragraph_length", "n_sentences"):
            if metric in mechanical.columns:
                val = mechanical[metric].dropna()
                if not val.empty:
                    bullets.append(f"`{metric}` mean: {_fmt_num(val.mean(), 2)}.")

    if not paragraphs and not bullets:
        paragraphs.append(unavailable_note("book anatomy", "No chapter/mechanical tables were supplied."))
        available = False

    return WrittenSection(
        key="anatomy",
        title="Book anatomy",
        paragraphs=paragraphs,
        bullets=bullets,
        available=available,
    )


def _section_emotional(
    findings: Mapping[str, Any], tables: Mapping[str, Any], sentences: Any = None
) -> WrittenSection:
    sentiment = as_dataframe(coalesce_data(tables.get("sentiment"), findings.get("sentiment")))
    emotions = as_dataframe(coalesce_data(tables.get("emotions"), findings.get("emotions")))
    arcs = findings.get("emotional_arcs") or findings.get("arcs") or {}
    change_points = as_records(findings.get("emotion_change_points") or [])

    paragraphs: list[str] = []
    bullets: list[str] = []
    evidence: list[dict[str, Any]] = []
    available = True

    if not sentiment.empty:
        score_col = next(
            (c for c in ("compound", "sentiment", "sentiment_score", "vader_compound") if c in sentiment.columns),
            None,
        )
        if score_col:
            s = sentiment[score_col].dropna()
            paragraphs.append(
                f"{CAUTION['measure']} a sentiment trajectory (`{score_col}`) with "
                f"mean {_fmt_num(s.mean(), 3)}, ranging from {_fmt_num(s.min(), 3)} "
                f"to {_fmt_num(s.max(), 3)}."
            )
            # Extremes as evidence
            if "passage_id" in sentiment.columns or "sentence_id" in sentiment.columns:
                idx_min = s.idxmin()
                idx_max = s.idxmax()
                for idx, label in ((idx_min, "low"), (idx_max, "high")):
                    row = sentiment.loc[idx]
                    pid = row.get("passage_id") or row.get("sentence_id")
                    text = row.get("text") or row.get("excerpt") or _lookup_text(sentences, pid)
                    evidence.append(
                        {
                            "metric": score_col,
                            "label": label,
                            "passage_id": pid,
                            "value": safe_float(row.get(score_col)),
                            "text": truncate_text(text, 180),
                        }
                    )
    else:
        available = False

    if isinstance(arcs, Mapping):
        for key in ("volatility", "entropy", "sustained_states", "reversals", "turning_points"):
            if key in arcs and arcs[key] is not None:
                bullets.append(f"Emotional arc field `{key}`: {_brief(arcs[key])}.")

    if not emotions.empty:
        emo_cols = [
            c
            for c in emotions.columns
            if c.lower()
            in {
                "joy",
                "sadness",
                "anger",
                "fear",
                "surprise",
                "disgust",
                "trust",
                "anticipation",
                "neutral",
            }
        ]
        if emo_cols:
            means = {c: float(emotions[c].mean()) for c in emo_cols if emotions[c].notna().any()}
            if means:
                top = sorted(means.items(), key=lambda kv: kv[1], reverse=True)[:3]
                bullets.append(
                    "Highest mean emotion scores: "
                    + ", ".join(f"`{k}`={_fmt_num(v, 3)}" for k, v in top)
                    + "."
                )

    for cp in change_points[:5]:
        bullets.append(
            f"Change point near `{cp.get('passage_id') or cp.get('position')}` "
            f"involving metrics {cp.get('metrics') or cp.get('signals') or 'n/a'}."
        )

    if not paragraphs and not bullets:
        paragraphs.append(unavailable_note("emotional behavior"))
        available = False
    elif paragraphs:
        paragraphs.append(
            f"{CAUTION['consistent']} measured shifts in affective scores rather than "
            "inferred authorial intent."
        )

    return WrittenSection(
        key="emotional",
        title="Emotional behavior",
        paragraphs=paragraphs,
        bullets=bullets,
        evidence=evidence,
        available=available,
    )


def _section_pacing(
    findings: Mapping[str, Any], tables: Mapping[str, Any], sentences: Any = None
) -> WrittenSection:
    pacing = as_dataframe(coalesce_data(tables.get("pacing"), findings.get("pacing")))
    rhythm = findings.get("structural_rhythm") or {}
    paragraphs: list[str] = []
    bullets: list[str] = []
    evidence: list[dict[str, Any]] = []
    available = True

    if not pacing.empty:
        score_col = next(
            (c for c in ("pacing_score", "pacing", "composite_pacing") if c in pacing.columns),
            None,
        )
        if score_col:
            s = pacing[score_col].dropna()
            paragraphs.append(
                f"{CAUTION['measure']} a pacing trajectory (`{score_col}`) with "
                f"mean {_fmt_num(s.mean(), 3)}. Component columns present: "
                + ", ".join(
                    f"`{c}`" for c in pacing.columns if c.startswith("component__") or c.startswith("pacing_")
                )
                + "."
            )
            # Dense / sparse regions
            q_hi = s.quantile(0.9)
            q_lo = s.quantile(0.1)
            hi = pacing[pacing[score_col] >= q_hi].head(3)
            lo = pacing[pacing[score_col] <= q_lo].head(3)
            for _, row in hi.iterrows():
                pid = row.get("passage_id") or row.get("sentence_id") or row.get("chapter_id")
                text = row.get("text") or _lookup_text(sentences, row.get("sentence_id") or pid)
                evidence.append(
                    {
                        "metric": score_col,
                        "label": "high_density",
                        "passage_id": pid,
                        "value": safe_float(row.get(score_col)),
                        "text": truncate_text(text, 180),
                    }
                )
            for _, row in lo.iterrows():
                pid = row.get("passage_id") or row.get("sentence_id") or row.get("chapter_id")
                text = row.get("text") or _lookup_text(sentences, row.get("sentence_id") or pid)
                evidence.append(
                    {
                        "metric": score_col,
                        "label": "low_density",
                        "passage_id": pid,
                        "value": safe_float(row.get(score_col)),
                        "text": truncate_text(text, 180),
                    }
                )
            bullets.append(
                f"High-density threshold (90th pct of `{score_col}`): {_fmt_num(q_hi, 3)}; "
                f"low-density (10th pct): {_fmt_num(q_lo, 3)}."
            )
        else:
            bullets.append(
                "Pacing table present but no composite `pacing_score` column; "
                "component values are retained for inspection."
            )
            for col in list(pacing.columns)[:8]:
                if pacing[col].dtype.kind in "fcib":
                    bullets.append(f"`{col}` mean: {_fmt_num(pacing[col].mean(), 3)}.")
    else:
        available = False
        paragraphs.append(unavailable_note("pacing and rhythm"))

    if isinstance(rhythm, Mapping) and rhythm:
        for key in ("cycles", "buildup_release", "dense_sparse", "irregular_sections"):
            if key in rhythm:
                bullets.append(f"Structural rhythm `{key}`: {_brief(rhythm[key])}.")

    if paragraphs and available:
        paragraphs.append(
            f"{CAUTION['pattern']} local acceleration or slowdown where multiple "
            "observable components move together; see component columns for the formula inputs."
        )

    return WrittenSection(
        key="pacing",
        title="Pacing and rhythm",
        paragraphs=paragraphs,
        bullets=bullets,
        evidence=evidence,
        available=available,
    )


def _section_themes(
    findings: Mapping[str, Any],
    tables: Mapping[str, Any],
    sentences: Any = None,
    topics_meta: Mapping[str, Any] | None = None,
) -> WrittenSection:
    topics = as_dataframe(coalesce_data(tables.get("topics"), findings.get("topics")))
    motifs = findings.get("motifs") or []
    paragraphs: list[str] = []
    bullets: list[str] = []
    evidence: list[dict[str, Any]] = []
    available = True

    # Topic labels/terms live in topics_meta.json (BERTopic-style ``TopicInfo``
    # records), not on the topics.parquet assignment rows themselves.
    topic_info = (topics_meta or {}).get("topics") if isinstance(topics_meta, Mapping) else None
    label_by_id: dict[int, str] = {}
    terms_by_id: dict[int, list[str]] = {}
    representatives_by_id: dict[int, list[str]] = {}
    if isinstance(topic_info, Sequence):
        for rec in topic_info:
            if not isinstance(rec, Mapping) or rec.get("topic_id") is None:
                continue
            try:
                tid = int(rec["topic_id"])
            except (TypeError, ValueError):
                continue
            label_by_id[tid] = rec.get("label") or rec.get("name") or f"topic_{tid}"
            terms_by_id[tid] = list(rec.get("terms") or [])
            representatives_by_id[tid] = list(rec.get("representative_ids") or [])

    topic_summary = findings.get("topic_summary") or findings.get("major_topics")
    if topic_summary:
        paragraphs.append(
            f"{CAUTION['measure']} the following major topic labels from the topic model: "
            f"{_brief(topic_summary)}."
        )
    elif not topics.empty and "topic_id" in topics.columns:
        # Prefer confidently-assigned rows; "outlier"/"weak_evidence" rows are
        # mostly bucketed into the sentinel -1 topic and would otherwise dominate.
        assigned = topics
        if "status" in topics.columns:
            strong = topics[topics["status"].astype(str) == "assigned"]
            if not strong.empty:
                assigned = strong
            else:
                non_outlier = topics[topics["status"].astype(str) != "outlier"]
                if not non_outlier.empty:
                    assigned = non_outlier
        counts = assigned["topic_id"].dropna().astype(int).value_counts().head(5)
        if not counts.empty:
            def _label(tid: int) -> str:
                return label_by_id.get(tid, f"topic_{tid}")

            paragraphs.append(
                f"{CAUTION['measure']} topic prevalence led by: "
                + ", ".join(f"`{_label(int(t))}` ({int(c)} sentences)" for t, c in counts.items())
                + "."
            )
            for tid, _count in list(counts.items())[:3]:
                tid = int(tid)
                terms = terms_by_id.get(tid)
                if terms:
                    bullets.append(f"Topic `{_label(tid)}` top terms: {', '.join(terms[:6])}.")
                sample_id = next(iter(representatives_by_id.get(tid, [])), None)
                if sample_id is None and "id" in assigned.columns:
                    subset = assigned[assigned["topic_id"].astype(int) == tid]
                    if not subset.empty:
                        sample_id = subset.iloc[0].get("id")
                text = _lookup_text(sentences, sample_id)
                if sample_id is not None:
                    evidence.append(
                        {
                            "metric": "topic_prevalence",
                            "passage_id": sample_id,
                            "text": truncate_text(text, 180),
                            "topic": _label(tid),
                        }
                    )
        else:
            available = False
            paragraphs.append(unavailable_note("themes and semantic movement"))
    else:
        available = False
        paragraphs.append(unavailable_note("themes and semantic movement"))

    if isinstance(motifs, Sequence):
        for motif in list(motifs)[:5]:
            if isinstance(motif, Mapping):
                bullets.append(
                    f"Motif `{motif.get('motif_id') or motif.get('id')}`: "
                    f"{motif.get('description') or motif.get('terms')}; "
                    f"occurrences={motif.get('n_occurrences') or motif.get('count') or 'n/a'}."
                )
                for pass_ref in (motif.get("passages") or motif.get("supporting_passages") or [])[:2]:
                    if isinstance(pass_ref, Mapping):
                        evidence.append(
                            {
                                "metric": "motif",
                                "passage_id": pass_ref.get("passage_id"),
                                "text": pass_ref.get("text"),
                            }
                        )

    drift = findings.get("semantic_drift")
    if drift is not None:
        bullets.append(f"Semantic drift summary: {_brief(drift)}.")

    return WrittenSection(
        key="themes",
        title="Themes and semantic movement",
        paragraphs=paragraphs,
        bullets=bullets,
        evidence=evidence,
        available=available,
    )


def _section_syntax(
    findings: Mapping[str, Any],
    tables: Mapping[str, Any],
    profile: Mapping[str, Any],
) -> WrittenSection:
    syntax = as_dataframe(coalesce_data(tables.get("syntax"), findings.get("syntax")))
    # analyze_lexical has no bare "sentence" frame — ttr/mtld/hapax live only in
    # the "lexical_diversity" sidecar (lexical_diversity.parquet), never in a
    # "lexical" table.
    lexical = as_dataframe(coalesce_data(tables.get("lexical_diversity"), findings.get("lexical")))
    fingerprint = (
        findings.get("stylistic_fingerprint")
        or profile.get("stylistic_fingerprint")
        or findings.get("fingerprint")
        or profile.get("fingerprint")
        or {}
    )

    paragraphs: list[str] = []
    bullets: list[str] = []
    available = True

    if not syntax.empty:
        # pos_syntax.py's sentence-level columns are "dep_tree_depth_mean" and
        # "clause_density" (not "mean_dependency_depth"/"syntactic_complexity",
        # which never appear anywhere in the pipeline).
        for col in ("dep_tree_depth_mean", "clause_density", "mean_sentence_length"):
            if col in syntax.columns:
                bullets.append(f"`{col}` mean: {_fmt_num(syntax[col].mean(), 3)}.")
        paragraphs.append(
            f"{CAUTION['measure']} variation in syntactic proxies across the book; "
            "values are measurement-based and do not imply literary quality."
        )
    if not lexical.empty:
        for col in ("ttr", "mtld", "hapax_ratio", "lexical_diversity"):
            if col in lexical.columns:
                bullets.append(f"Lexical `{col}` mean: {_fmt_num(lexical[col].mean(), 3)}.")

    if isinstance(fingerprint, Mapping) and fingerprint:
        dims = fingerprint.get("dimensions") or fingerprint
        if isinstance(dims, Mapping):
            top = sorted(
                (
                    (k, num)
                    for k, v in dims.items()
                    if (num := safe_float(v)) is not None
                ),
                key=lambda kv: abs(kv[1]),
                reverse=True,
            )[:6]
            if top:
                paragraphs.append(
                    f"{CAUTION['measure']} a stylistic fingerprint with notable dimensions: "
                    + ", ".join(f"`{k}`={_fmt_num(v, 3)}" for k, v in top)
                    + "."
                )
        elif isinstance(dims, Sequence):
            scored: list[tuple[str, float]] = []
            for rec in dims:
                if not isinstance(rec, Mapping):
                    continue
                name = rec.get("dimension") or rec.get("name") or rec.get("id")
                num = safe_float(rec.get("value") if rec.get("value") is not None else rec.get("score"))
                if name is not None and num is not None:
                    scored.append((str(name), num))
            scored.sort(key=lambda kv: abs(kv[1]), reverse=True)
            top = scored[:6]
            if top:
                paragraphs.append(
                    f"{CAUTION['measure']} a stylistic fingerprint with notable dimensions: "
                    + ", ".join(f"`{k}`={_fmt_num(v, 3)}" for k, v in top)
                    + "."
                )
    if not paragraphs and not bullets:
        available = False
        paragraphs.append(unavailable_note("syntax and style"))

    return WrittenSection(
        key="syntax",
        title="Syntax and style",
        paragraphs=paragraphs,
        bullets=bullets,
        available=available,
    )


def _section_entities(findings: Mapping[str, Any], tables: Mapping[str, Any]) -> WrittenSection:
    entities = as_dataframe(coalesce_data(tables.get("entities"), findings.get("entities")))
    mentions = as_dataframe(
        coalesce_data(tables.get("entities_mentions"), findings.get("entities_mentions"))
    )
    sentences = as_dataframe(coalesce_data(tables.get("sentences"), findings.get("sentences")))
    cooccur = findings.get("entity_cooccurrence") or findings.get("cooccurrence") or []
    paragraphs: list[str] = []
    bullets: list[str] = []
    evidence: list[dict[str, Any]] = []
    available = True

    def _mention_excerpt(entity_name: Any) -> tuple[str | None, str | None]:
        if mentions.empty or entity_name is None:
            return None, None
        name = str(entity_name).casefold()
        name_cols = [c for c in ("canonical_name", "text", "entity", "name") if c in mentions.columns]
        if not name_cols:
            return None, None
        mask = False
        for c in name_cols:
            mask = mask | mentions[c].astype(str).str.casefold().eq(name)
        hit = mentions.loc[mask]
        if hit.empty:
            return None, None
        row = hit.iloc[0]
        text = row.get("text")
        sid = row.get("sentence_id") or row.get("id") or row.get("passage_id")
        if (not text or not str(text).strip()) and sid is not None and not sentences.empty:
            text = _lookup_text(sentences, sid)
        return (str(sid) if sid is not None else None), (
            truncate_text(str(text), 180) if text else None
        )

    if not entities.empty:
        name_col = next(
            (c for c in ("entity", "name", "canonical_name", "text") if c in entities.columns),
            None,
        )
        count_col = next(
            (c for c in ("count", "n_mentions", "frequency", "mentions") if c in entities.columns),
            None,
        )
        if name_col:
            if count_col:
                top = entities.sort_values(count_col, ascending=False).head(8)
            else:
                top = entities.head(8)
            paragraphs.append(
                f"{CAUTION['measure']} frequent named entities including: "
                + ", ".join(
                    f"`{row[name_col]}`"
                    + (
                        f" ({int(row[count_col])})"
                        if count_col and safe_float(row.get(count_col)) is not None
                        else ""
                    )
                    for _, row in top.iterrows()
                )
                + "."
            )
            for _, row in top.head(3).iterrows():
                passage_id = row.get("first_passage_id") or row.get("passage_id") or row.get(
                    "sentence_id"
                )
                text = row.get("example") or row.get("text")
                if not text or not str(text).strip() or not passage_id:
                    m_id, m_text = _mention_excerpt(row.get(name_col))
                    passage_id = passage_id or m_id
                    text = text or m_text
                evidence.append(
                    {
                        "metric": "entity_presence",
                        "passage_id": passage_id,
                        "text": truncate_text(str(text), 180) if text else None,
                        "entity": row.get(name_col),
                    }
                )
    else:
        available = False
        paragraphs.append(unavailable_note("characters and entities"))

    if isinstance(cooccur, Sequence):
        for edge in list(cooccur)[:5]:
            if isinstance(edge, Mapping):
                bullets.append(
                    f"Co-occurrence `{edge.get('source')}`–`{edge.get('target')}` "
                    f"weight={edge.get('weight') or edge.get('count')}."
                )

    transitions = findings.get("entity_transitions") or []
    for tr in list(transitions)[:3]:
        if isinstance(tr, Mapping):
            bullets.append(f"Entity timeline transition: {_brief(tr)}.")

    return WrittenSection(
        key="entities",
        title="Characters and entities",
        paragraphs=paragraphs,
        bullets=bullets,
        evidence=evidence,
        available=available,
    )


def _section_cross_signal(
    findings: Mapping[str, Any],
    tables: Mapping[str, Any] | None = None,
    sentences: Any = None,
) -> WrittenSection:
    cross = findings.get("cross_signal_findings") or findings.get("cross_signals") or []
    tables = tables or {}
    paragraphs: list[str] = []
    bullets: list[str] = []
    evidence: list[dict[str, Any]] = []
    available = True

    if isinstance(cross, Sequence) and cross:
        paragraphs.append(
            f"{CAUTION['pattern']} coordinated movement across multiple signals "
            "at the following locations (interpretation remains provisional):"
        )
        for item in list(cross)[:10]:
            if isinstance(item, Mapping):
                signals = item.get("signals") or item.get("metrics") or []
                loc = item.get("passage_id") or item.get("chapter_id") or item.get("position")
                desc = item.get("description") or item.get("summary") or "multi-signal change"
                bullets.append(f"At `{loc}`: {desc} (signals: {signals}).")
                evidence.append(
                    {
                        "metric": "cross_signal",
                        "passage_id": loc,
                        "signals": signals,
                        "text": truncate_text(item.get("excerpt") or item.get("text"), 180),
                    }
                )
    else:
        # Fall back to detected multi-signal change points (analysis/change_points.parquet),
        # which already flag where several measured signals move together.
        change_points = as_dataframe(coalesce_data(tables.get("change_points"), findings.get("change_points")))
        if not change_points.empty and "signals" in change_points.columns:
            paragraphs.append(
                f"{CAUTION['pattern']} coordinated movement across multiple signals "
                "at the following detected change points (interpretation remains provisional):"
            )
            ranked = change_points
            if "n_signals" in ranked.columns:
                ranked = ranked.sort_values("n_signals", ascending=False)
            for _, row in ranked.head(10).iterrows():
                signals = _parse_maybe_json(row.get("signals"))
                if signals is not None and hasattr(signals, "__iter__") and not isinstance(signals, (str, bytes)):
                    signals = list(signals)
                loc = _clean_scalar(row.get("chapter_id")) or _clean_scalar(row.get("position"))
                sid = row.get("sentence_id")
                desc = row.get("explanation") or "Multiple measured signals changed together."
                bullets.append(f"At `{loc}` (`{sid}`): {desc} (signals: {signals}).")
                excerpt = _lookup_text(sentences, sid)
                if not _looks_like_junk_evidence(excerpt):
                    evidence.append(
                        {
                            "metric": "cross_signal",
                            "passage_id": sid,
                            "signals": signals,
                            "text": truncate_text(excerpt, 180),
                        }
                    )
            bullets = _dedupe_lines(bullets)
        else:
            available = False
            paragraphs.append(
                unavailable_note(
                    "cross-signal findings",
                    "No multi-signal change records were supplied in findings.",
                )
            )

    return WrittenSection(
        key="cross_signal",
        title="Cross-signal findings",
        paragraphs=paragraphs,
        bullets=bullets,
        evidence=evidence,
        available=available,
    )


def _section_distinctive(
    findings: Mapping[str, Any],
    corpus_context: Mapping[str, Any],
    profile: Mapping[str, Any] | None = None,
) -> WrittenSection:
    distinctive = (
        findings.get("distinctive_features")
        or corpus_context.get("distinctive_features")
        or corpus_context.get("distinguishing")
        or []
    )
    neighbors = corpus_context.get("nearest_neighbors") or findings.get("nearest_neighbors") or []
    profile = profile or {}
    paragraphs: list[str] = []
    bullets: list[str] = []
    available = True

    if distinctive:
        paragraphs.append(
            f"{CAUTION['measure']} characteristics that most distinguish this book "
            "from the rest of the analyzed collection (comparison-relative, not evaluative):"
        )
        if isinstance(distinctive, Sequence):
            for item in list(distinctive)[:8]:
                if isinstance(item, Mapping):
                    bullets.append(
                        f"`{item.get('feature') or item.get('metric')}`: "
                        f"{item.get('description') or item.get('note') or _brief(item)}"
                    )
                else:
                    bullets.append(str(item))
        elif isinstance(distinctive, Mapping):
            for k, v in list(distinctive.items())[:8]:
                bullets.append(f"`{k}`: {_brief(v)}")
    else:
        # No corpus-relative comparison was supplied. Fall back to this book's own
        # stylistic fingerprint dimensions with the most extreme values, clearly
        # labeled as book-level (not a comparison against the rest of the collection).
        dims = deep_get(profile, "fingerprint", "dimensions")
        scored: list[tuple[str, float, str | None]] = []
        if isinstance(dims, Sequence):
            for dim in dims:
                if not isinstance(dim, Mapping):
                    continue
                val = safe_float(dim.get("value"))
                if val is None:
                    continue
                scored.append((str(dim.get("dimension") or dim.get("name") or "dimension"), val, dim.get("documentation")))
        scored.sort(key=lambda t: abs(t[1]), reverse=True)
        if scored:
            paragraphs.append(
                f"{CAUTION['measure']} this book's own stylistic fingerprint most prominently on: "
                + ", ".join(f"`{name}`={_fmt_num(val, 3)}" for name, val, _ in scored[:6])
                + ". No corpus comparison was available for this run, so this reflects the book's own "
                "fingerprint values only, not what distinguishes it from other books."
            )
            for name, _val, doc in scored[:6]:
                if doc:
                    bullets.append(f"`{name}`: {doc}")
        else:
            available = False
            paragraphs.append(
                unavailable_note(
                    "distinctive features",
                    "Corpus comparison context was not provided for this book.",
                )
            )

    if neighbors:
        paragraphs.append(
            f"{CAUTION['consistent']} nearest-neighbor resemblance on the recorded similarity "
            "metrics (not a complete literary judgment):"
        )
        for nb in list(neighbors)[:5]:
            if isinstance(nb, Mapping):
                bullets.append(
                    f"`{nb.get('book_id') or nb.get('title')}` "
                    f"score={nb.get('score') or nb.get('similarity')} "
                    f"({nb.get('kind') or nb.get('metric') or 'similarity'})."
                )

    return WrittenSection(
        key="distinctive",
        title="Distinctive features",
        paragraphs=paragraphs,
        bullets=bullets,
        available=available,
    )


def _section_evidence(findings: Mapping[str, Any]) -> WrittenSection:
    passages = findings.get("evidence_passages") or findings.get("evidence") or []
    paragraphs = [
        "Short excerpts below support major measured findings. "
        "Only brief, legally reasonable snippets are retained."
    ]
    bullets: list[str] = []
    evidence: list[dict[str, Any]] = []
    available = True

    if isinstance(passages, Sequence) and passages:
        for item in list(passages)[:12]:
            if not isinstance(item, Mapping):
                continue
            pid = item.get("passage_id") or item.get("sentence_id") or item.get("paragraph_id")
            metric = item.get("metric") or item.get("supports") or "finding"
            text = truncate_text(item.get("text") or item.get("excerpt"), 200)
            if _looks_like_junk_evidence(text):
                continue
            bullets.append(f"`{metric}` @ `{pid}`: {text}")
            evidence.append(
                {
                    "metric": metric,
                    "passage_id": pid,
                    "text": text,
                }
            )
    else:
        available = False
        paragraphs.append(
            "No dedicated evidence-passage list was supplied; "
            "section-level evidence lists above still cite passage identifiers when available."
        )

    return WrittenSection(
        key="evidence",
        title="Evidence passages",
        paragraphs=paragraphs,
        bullets=bullets,
        evidence=evidence,
        available=available,
    )


def _section_uncertainty(
    findings: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> WrittenSection:
    limitations = findings.get("limitations") or findings.get("uncertainty") or []
    warnings = findings.get("warnings") or metadata.get("warnings") or []
    paragraphs = [
        f"{CAUTION['limited']} several analytical steps depend on model assumptions, "
        "language coverage, and extraction confidence. The following items were recorded:"
    ]
    bullets: list[str] = []

    defaults = [
        "Ambiguous chapter boundaries may affect trajectory alignment.",
        "Entity merges may be low-confidence when names are sparse or ambiguous.",
        "Emotion and sentiment models have known domain biases.",
        "Topic assignments can be uncertain for short chapters.",
        "Interpretations are plausible patterns, not conclusive claims about plot or intent.",
    ]
    if isinstance(limitations, Sequence) and limitations:
        for item in limitations:
            bullets.append(str(item) if not isinstance(item, Mapping) else _brief(item))
    else:
        bullets.extend(defaults)

    if isinstance(warnings, Sequence):
        for w in list(warnings)[:10]:
            bullets.append(f"Warning: {_brief(w) if not isinstance(w, str) else w}")

    disabled = findings.get("disabled_analyses") or metadata.get("disabled_analyses") or []
    for d in list(disabled)[:8]:
        bullets.append(f"Disabled analysis: {_brief(d) if not isinstance(d, str) else d}")

    return WrittenSection(
        key="uncertainty",
        title="Uncertainty and limitations",
        paragraphs=paragraphs,
        bullets=bullets,
        available=True,
    )


def _optional_llm_polish(
    sections: list[WrittenSection],
    findings: Mapping[str, Any],
    llm_client: Any,
) -> list[WrittenSection]:
    """Optionally rewrite section prose with a local LLM under strict constraints."""
    evidence_index = []
    for section in sections:
        for ev in section.evidence:
            evidence_index.append(ev)

    polished: list[WrittenSection] = []
    for section in sections:
        prompt = (
            "Rewrite the following analytical section using only the provided facts. "
            "Use cautious language such as 'measurements show' and 'consistent with'. "
            "Do not invent plot events, characters, or authorial intentions. "
            "Reference metric names and passage IDs that appear in the evidence. "
            f"Section title: {section.title}\n"
            f"Paragraphs: {json.dumps(section.paragraphs)}\n"
            f"Bullets: {json.dumps(section.bullets)}\n"
            f"Evidence: {json.dumps(section.evidence)}\n"
        )
        text = llm_client.complete(prompt, evidence=section.evidence)
        if not text or not isinstance(text, str):
            polished.append(section)
            continue
        # Validate referenced passage IDs exist in evidence or findings
        known_ids = {
            str(ev.get("passage_id"))
            for ev in evidence_index
            if ev.get("passage_id") is not None
        }
        # Keep original evidence; replace paragraphs with LLM text split lightly
        new_paras = [p.strip() for p in text.split("\n\n") if p.strip()]
        # Drop paragraphs that invent unknown passage IDs (heuristic)
        cleaned = []
        for para in new_paras:
            ids_in_para = [tok.strip("`'\".,:;()") for tok in para.split() if "__" in tok]
            if ids_in_para and known_ids and not any(i in known_ids for i in ids_in_para):
                continue
            cleaned.append(para)
        polished.append(
            WrittenSection(
                key=section.key,
                title=section.title,
                paragraphs=cleaned or section.paragraphs,
                bullets=section.bullets,
                evidence=section.evidence,
                available=section.available,
            )
        )
    return polished


def _fmt_num(value: Any, digits: int = 0) -> str:
    num = safe_float(value)
    if num is None:
        return "n/a"
    # Integer-valued counts should never render as ``50045.00``.
    if float(num).is_integer():
        return f"{int(num):,}"
    return f"{num:,.{digits}f}"


_JUNK_EVIDENCE_PATTERNS = (
    "<!--",
    "-->",
    "<!—",
    "—>",
    "#include",
    "virtual=",
    "isbn:titlepage",
    "buy the book",
    "copyright ©",
    "all rights reserved",
    "www.",
    "http://",
    "https://",
    "ga-books",
)


def _looks_like_junk_evidence(text: Any) -> bool:
    if not text:
        return True
    lowered = str(text).strip().lower()
    if len(lowered) < 8:
        return True
    # SSI / HTML-comment leftovers sometimes use unicode dashes instead of <!-- -->.
    if "#include" in lowered or "virtual=" in lowered:
        return True
    if lowered.startswith("<!") or "include virtual" in lowered:
        return True
    return any(p in lowered for p in _JUNK_EVIDENCE_PATTERNS)


def _filter_evidence(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for row in rows:
        text = row.get("text") or row.get("excerpt")
        if _looks_like_junk_evidence(text):
            continue
        cleaned.append(row)
    return cleaned


def _clean_scalar(value: Any) -> Any:
    """Return *value*, or ``None`` for a float NaN (avoids literal "nan" text).

    Pandas represents a missing ``chapter_id`` as ``float('nan')``, which is
    truthy in Python (``nan or fallback`` evaluates to ``nan``, not
    ``fallback``) — so a bare ``row.get("chapter_id") or row.get("position")``
    would render the literal string ``"nan"`` instead of falling through.
    """
    if isinstance(value, float) and value != value:  # noqa: PLR0124 - NaN check without importing math
        return None
    return value


def _parse_maybe_json(value: Any) -> Any:
    """Parse a JSON-stringified list/dict cell (parquet round-trip artifact)."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (TypeError, ValueError):
            return value
    return value


def _dedupe_lines(lines: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for line in lines:
        key = str(line).strip()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(str(line))
    return out


def _resolve_extraction_confidence(
    findings: Mapping[str, Any],
    metadata: Mapping[str, Any],
    profile: Mapping[str, Any] | None = None,
) -> str | None:
    """Prefer the most conservative / up-to-date extraction confidence."""
    profile = profile or {}
    structure_status = (
        deep_get(findings, "extraction_quality", "structure_status")
        or deep_get(profile, "extraction_quality", "structure_status")
        or (deep_get(findings, "extraction_quality", "structure_gate") or {}).get("structure_status")
        or (deep_get(profile, "extraction_quality", "structure_gate") or {}).get("structure_status")
    )
    candidates: list[str] = []
    meta_quality = metadata.get("extraction_quality")
    for source in (
        deep_get(findings, "extraction_quality", "overall_confidence"),
        deep_get(profile, "extraction_quality", "overall_confidence"),
        deep_get(metadata, "extraction_quality", "overall_confidence")
        if isinstance(meta_quality, Mapping)
        else None,
        meta_quality if isinstance(meta_quality, str) else None,
    ):
        if source is None:
            continue
        text = str(source).strip().lower()
        if text:
            candidates.append(text)
    if structure_status == "failed_structure":
        candidates.append("low")
    elif structure_status in {"degraded", "unavailable"}:
        candidates.append("medium")
    if not candidates:
        return None
    rank = {"low": 0, "medium": 1, "med": 1, "high": 2}
    # Prefer lowest confidence when sources disagree (stale findings vs quality report).
    return min(candidates, key=lambda c: rank.get(c, 1))


def _brief(value: Any, limit: int = 160) -> str:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return truncate_text(str(value), limit)
    try:
        return truncate_text(json.dumps(value, ensure_ascii=False, default=str), limit)
    except TypeError:
        return truncate_text(str(value), limit)
