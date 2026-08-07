"""Stage handlers that wire extraction and analysis into the pipeline runner.

Each handler receives ``job``, ``config``, ``layout``, ``device``, and ``ctx``
(and ``books`` for corpus stages). Handlers persist artifacts under the book
output layout and return :class:`StageResult`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from book_analyzer.logging_utils import get_logger
from book_analyzer.persistence.io import (
    read_parquet,
    write_json,
    write_jsonl,
    write_parquet,
)
from book_analyzer.persistence.paths import OutputLayout, ensure_book_layout
from book_analyzer.pipeline.device import DeviceInfo
from book_analyzer.pipeline.stages import StageName, StageResult

logger = get_logger(__name__)


# --------------------------------------------------------------------------- helpers


def _book_paths(layout: OutputLayout, book_id: str) -> dict[str, Path]:
    ensure_book_layout(layout, book_id)
    return {
        "root": layout.book_dir(book_id),
        "meta": layout.book_metadata_dir(book_id),
        "source": layout.book_source_dir(book_id),
        "text": layout.book_text_dir(book_id),
        "analysis": layout.book_analysis_dir(book_id),
        "embeddings": layout.book_embeddings_dir(book_id),
        "quality": layout.book_quality_dir(book_id),
        "report": layout.book_report_dir(book_id),
    }


_MATTER_KINDS = frozenset({"front_matter", "back_matter"})


def _filter_included_frame(df: Any) -> Any:
    """Drop rows excluded from analysis (and front/back-matter kinds when present)."""
    if df is None or getattr(df, "empty", True):
        return df
    out = df
    if "included_in_analysis" in out.columns:
        out = out[out["included_in_analysis"].fillna(True).astype(bool)]
    if "kind" in out.columns:
        out = out[~out["kind"].astype(str).isin(_MATTER_KINDS)]
    return out


def _matter_section_ids(text_dir: Path) -> set[str]:
    """Section ids classified as front/back matter (never analyzed)."""
    path = text_dir / "sections.parquet"
    if not path.exists():
        return set()
    try:
        sec = read_parquet(path)
    except Exception:  # noqa: BLE001
        return set()
    if sec is None or getattr(sec, "empty", True) or "kind" not in sec.columns:
        return set()
    if "section_id" not in sec.columns:
        return set()
    matter = sec[sec["kind"].astype(str).isin(_MATTER_KINDS)]
    return {str(s) for s in matter["section_id"].tolist()}


def _sentences_from_parquet(text_dir: Path) -> list[dict[str, Any]]:
    path = text_dir / "sentences.parquet"
    if not path.exists():
        return []
    df = read_parquet(path)
    if df is None or getattr(df, "empty", True):
        return []
    if "included_in_analysis" in df.columns:
        df = df[df["included_in_analysis"].fillna(True).astype(bool)]
    # Hard exclude front/back matter even if a flag was wrong.
    matter_ids = _matter_section_ids(text_dir)
    if matter_ids and "section_id" in df.columns:
        df = df[~df["section_id"].astype(str).isin(matter_ids)]
    return df.to_dict(orient="records")


def _paragraphs_from_parquet(text_dir: Path) -> list[dict[str, Any]]:
    path = text_dir / "paragraphs.parquet"
    if not path.exists():
        return []
    df = read_parquet(path)
    if df is None or getattr(df, "empty", True):
        return []
    if "included_in_analysis" in df.columns:
        df = df[df["included_in_analysis"].fillna(True).astype(bool)]
    matter_ids = _matter_section_ids(text_dir)
    if matter_ids and "section_id" in df.columns:
        df = df[~df["section_id"].astype(str).isin(matter_ids)]
    return df.to_dict(orient="records")


def _chapters_from_parquet(text_dir: Path) -> list[dict[str, Any]]:
    path = text_dir / "chapters.parquet"
    if not path.exists():
        return []
    df = read_parquet(path)
    if df is None or getattr(df, "empty", True):
        return []
    df = _filter_included_frame(df)
    return df.to_dict(orient="records")


def _load_analysis_frame(analysis_dir: Path, stem: str, key: str = "sentence") -> pd.DataFrame | None:
    """Load a parquet; if multi-level was saved as JSON sidecar, prefer parquet."""
    path = analysis_dir / f"{stem}.parquet"
    if path.exists():
        try:
            return read_parquet(path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed reading %s: %s", path, exc)
    multi = analysis_dir / f"{stem}_levels.json"
    if multi.exists():
        try:
            data = json.loads(multi.read_text(encoding="utf-8"))
            frame = data.get(key)
            if isinstance(frame, list):
                return pd.DataFrame(frame)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed reading %s: %s", multi, exc)
    return None


def _persist_analysis_result(
    analysis_dir: Path,
    stem: str,
    result: dict[str, Any],
    *,
    primary_key: str = "sentence",
) -> list[Path]:
    """Write primary dataframe as parquet and nested structures as JSON."""
    analysis_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    primary = result.get(primary_key)
    if isinstance(primary, pd.DataFrame) and not primary.empty:
        p = write_parquet(analysis_dir / f"{stem}.parquet", primary)
        written.append(p)
    elif isinstance(primary, list) and primary:
        p = write_parquet(analysis_dir / f"{stem}.parquet", pd.DataFrame(primary))
        written.append(p)

    # Persist other DataFrame levels
    levels: dict[str, Any] = {}
    meta_blob: dict[str, Any] = {}
    for key, value in result.items():
        if key == primary_key:
            continue
        if isinstance(value, pd.DataFrame):
            if not value.empty:
                p = write_parquet(analysis_dir / f"{stem}_{key}.parquet", value)
                written.append(p)
            levels[key] = "parquet"
        elif isinstance(value, dict):
            meta_blob[key] = _jsonable(value)
        elif isinstance(value, list):
            meta_blob[key] = _jsonable(value)
        else:
            meta_blob[key] = _jsonable(value)

    if meta_blob:
        p = write_json(analysis_dir / f"{stem}_meta.json", meta_blob)
        written.append(p)
    return written


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient="records")
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:  # noqa: BLE001
            pass
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def _emotion_sequence(frame: pd.DataFrame | None) -> list[str] | None:
    if frame is None or getattr(frame, "empty", True):
        return None
    col = "dominant_emotion" if "dominant_emotion" in frame.columns else None
    if not col:
        return None
    return [str(x) for x in frame[col].tolist()]


def _prefer_frame(*frames: pd.DataFrame | None) -> pd.DataFrame | None:
    """Return the first non-None, non-empty DataFrame without boolean evaluation."""
    for frame in frames:
        if frame is None:
            continue
        if isinstance(frame, pd.DataFrame) and not frame.empty:
            return frame
    for frame in frames:
        if isinstance(frame, pd.DataFrame):
            return frame
    return None


def _language_info(meta: dict[str, Any]) -> dict[str, Any]:
    """Resolve detected vs. declared language for gating English-only analyses.

    Detected language (from :mod:`book_analyzer.text.language`, populated at
    extract time) takes priority over the EPUB-declared ``dc:language``
    metadata, which is frequently missing or wrong.
    """
    lang_meta = meta.get("language")
    declared: str | None = None
    if isinstance(lang_meta, dict):
        declared = lang_meta.get("normalized") or lang_meta.get("original")
    elif isinstance(lang_meta, str):
        declared = lang_meta

    detected = meta.get("detected_language")
    status = meta.get("language_detection_status")
    confidence = meta.get("detected_language_confidence")

    effective = detected or declared or "en"
    return {
        "language": str(effective).strip().lower() if effective else "en",
        "language_confidence": confidence,
        "language_status": status,
        "declared_language": declared,
        "detected_language": detected,
    }


def _load_book_metadata(paths: dict[str, Path]) -> dict[str, Any]:
    meta_path = paths["meta"] / "book_metadata.json"
    if meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    return {}


def _corpus_result(stage: str, status: str, message: str, artifacts: dict[str, str] | None = None) -> StageResult:
    return StageResult(
        stage=stage,
        book_id="*",
        status=status,  # type: ignore[arg-type]
        message=message,
        artifacts=artifacts or {},
    )


def _unit_dicts_from_book(book: Any) -> tuple[list[dict], list[dict], list[dict]]:
    """Convert Book model to sentence/paragraph/chapter dicts for persistence.

    All paragraphs/sentences are written (including boilerplate) so
    ``included_in_analysis`` is inspectable in parquet. Analysis loaders
    filter to ``included_in_analysis=True`` before NLP stages.
    """
    sentences: list[dict[str, Any]] = []
    paragraphs: list[dict[str, Any]] = []
    chapters: list[dict[str, Any]] = []

    all_sents = [
        sent
        for section in book.sections
        for para in section.paragraphs
        for sent in para.sentences
    ]
    n_sent_total = len(all_sents)
    analysis_sents = [s for s in all_sents if s.included_in_analysis]
    n_analysis = len(analysis_sents)
    analysis_index = {id(s): i for i, s in enumerate(analysis_sents)}
    sent_i = 0
    for section in book.sections:
        for para in section.paragraphs:
            paragraphs.append(
                {
                    "paragraph_id": para.paragraph_id,
                    "chapter_id": para.chapter_id or section.chapter_id,
                    "section_id": section.section_id,
                    "text": para.text_normalized or para.text_preserved,
                    "text_preserved": para.text_preserved,
                    "text_normalized": para.text_normalized,
                    "content_hash": para.content_hash,
                    "included_in_analysis": bool(para.included_in_analysis),
                    "boilerplate_label": getattr(
                        getattr(para, "boilerplate_label", None),
                        "value",
                        getattr(para, "boilerplate_label", None),
                    ),
                }
            )
            for sent in para.sentences:
                if sent.included_in_analysis:
                    pos = analysis_index[id(sent)] / max(n_analysis - 1, 1)
                else:
                    pos = sent_i / max(n_sent_total - 1, 1)
                sentences.append(
                    {
                        "sentence_id": sent.sentence_id,
                        "paragraph_id": para.paragraph_id,
                        "chapter_id": sent.chapter_id or para.chapter_id or section.chapter_id,
                        "section_id": section.section_id,
                        "text": sent.text_normalized or sent.text_preserved,
                        "text_preserved": sent.text_preserved,
                        "text_normalized": sent.text_normalized,
                        "position": pos,
                        "char_offset": sent.char_start,
                        "content_hash": sent.content_hash,
                        "included_in_analysis": bool(sent.included_in_analysis),
                        "boilerplate_label": getattr(
                            getattr(sent, "boilerplate_label", None),
                            "value",
                            getattr(sent, "boilerplate_label", None),
                        ),
                    }
                )
                sent_i += 1

    for ch in book.chapters:
        chapters.append(
            {
                "chapter_id": ch.chapter_id,
                "title": ch.title,
                "index": ch.index,
                "kind": getattr(ch.kind, "value", ch.kind),
                "text": ch.text_normalized or ch.text_preserved,
                "confidence": ch.confidence,
                "boundary_reason": ch.boundary_reason,
                "included_in_analysis": bool(getattr(ch, "included_in_analysis", True)),
            }
        )
    return sentences, paragraphs, chapters


def _hf_pipeline_device(device: DeviceInfo) -> Any:
    """Map :class:`DeviceInfo` to a Hugging Face ``pipeline`` device argument."""
    if device.device == "cuda":
        try:
            import torch

            if torch.cuda.is_available():
                return device.device_index if device.device_index is not None else 0
        except ImportError:
            pass
        return -1
    if device.device == "mps":
        try:
            import torch

            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                return torch.device("mps")
        except Exception:  # noqa: BLE001
            pass
        return -1
    return -1


def _emotion_model_key(config: Any, device: DeviceInfo) -> str:
    idx = device.device_index if device.device_index is not None else ""
    return f"emotion:{config.models.emotion}:{device.device}:{idx}"


def _embed_model_key(config: Any, device: DeviceInfo) -> str:
    return f"embed:{config.models.embedding}:{device.sentence_transformers_device}"


# --------------------------------------------------------------------------- extract / segment


def handle_extract(*, job, config, layout, device, ctx, **_kwargs) -> StageResult:
    from book_analyzer.epub.extractor import ExtractorConfig, extract_book
    from book_analyzer.reporting.extraction_quality import write_extraction_quality_report
    from book_analyzer.text.normalize import NormalizeOptions

    paths = _book_paths(layout, job.book_id)
    ext_cfg = ExtractorConfig(
        normalize_options=NormalizeOptions(
            repair_split_words=config.segmentation.merge_hyphenation,
        ),
        keep_front_matter=config.segmentation.keep_front_matter,
        keep_back_matter=config.segmentation.keep_back_matter,
    )
    result = extract_book(job.source_path, run_id=ctx.run_id, config=ext_cfg)
    book = result.book
    # Align book_id with job (stable id from path+hash)
    if book.book_id != job.book_id:
        book.book_id = job.book_id
        book.metadata.book_id = job.book_id

    # Metadata
    meta = book.metadata.model_dump(mode="json")
    meta["book_id"] = job.book_id
    meta["source_path"] = str(job.source_path)
    meta["source_hash"] = job.source_hash
    write_json(paths["meta"] / "book_metadata.json", meta)
    write_json(
        paths["meta"] / "source_manifest.json",
        {
            "book_id": job.book_id,
            "source_path": str(job.source_path),
            "source_hash": job.source_hash,
            "run_id": ctx.run_id,
        },
    )
    write_json(
        paths["meta"] / "model_manifest.json",
        {
            "models": config.model_names(),
            "device": device.device,
            "schema_version": getattr(config, "schema_version", "1.0.0"),
        },
    )

    # Source layer
    write_json(paths["source"] / "spine.json", {"spine": book.spine_order})
    write_json(
        paths["source"] / "navigation.json",
        {"warnings": [w.model_dump(mode="json") for w in book.warnings]},
    )
    write_jsonl(
        paths["source"] / "raw_sections.jsonl",
        [
            {
                "section_id": s.section_id,
                "title": s.title,
                "kind": getattr(s.kind, "value", s.kind),
                "confidence": s.confidence,
                "boundary_reason": s.boundary_reason,
                "text_preserved": s.text_preserved,
                "included_in_analysis": s.included_in_analysis,
                "source_hrefs": s.source_hrefs,
                "spine_indices": s.spine_indices,
            }
            for s in book.sections
        ],
    )

    # Text layer
    (paths["text"] / "preserved_book.txt").write_text(book.text_preserved or "", encoding="utf-8")
    if book.text_normalized:
        (paths["text"] / "normalized_book.txt").write_text(book.text_normalized, encoding="utf-8")

    sentences, paragraphs, chapters = _unit_dicts_from_book(book)
    write_parquet(paths["text"] / "sentences.parquet", pd.DataFrame(sentences))
    write_parquet(paths["text"] / "paragraphs.parquet", pd.DataFrame(paragraphs))
    write_parquet(paths["text"] / "chapters.parquet", pd.DataFrame(chapters))
    write_parquet(
        paths["text"] / "sections.parquet",
        pd.DataFrame(
            [
                {
                    "section_id": s.section_id,
                    "chapter_id": s.chapter_id,
                    "title": s.title,
                    "kind": getattr(s.kind, "value", s.kind),
                    "confidence": s.confidence,
                    "boundary_reason": s.boundary_reason,
                    "included_in_analysis": s.included_in_analysis,
                    "n_paragraphs": len(s.paragraphs),
                }
                for s in book.sections
            ]
        ),
    )
    write_jsonl(
        paths["text"] / "excluded_segments.jsonl",
        [e.model_dump(mode="json") for e in book.excluded_segments],
    )

    quality = dict(book.extraction_quality or {})
    validation_payload: dict[str, Any] = {
        "ok": bool(getattr(result.validation, "ok", False)),
        "possibly_drm": bool(getattr(result.validation, "possibly_drm", False)),
        "package_path": getattr(result.validation, "package_path", None),
        "issues": [
            {
                "code": i.code,
                "message": i.message,
                "severity": i.severity,
                "details": i.details,
            }
            for i in getattr(result.validation, "issues", []) or []
        ],
    }
    quality.update(
        {
            "book_id": job.book_id,
            "success": result.success,
            "n_sections": len(book.sections),
            "n_chapters": len(book.chapters),
            "n_paragraphs": sum(1 for p in paragraphs if p.get("included_in_analysis", True)),
            "n_sentences": sum(1 for s in sentences if s.get("included_in_analysis", True)),
            "n_paragraphs_preserved": len(paragraphs),
            "n_sentences_preserved": len(sentences),
            "n_excluded": len(book.excluded_segments),
            "structure_status": (book.extraction_quality or {}).get("structure_status"),
            "overall_confidence": (book.extraction_quality or {}).get("overall_confidence"),
            "n_warnings": len(book.warnings),
            "validation": validation_payload,
        }
    )
    # Sample passages (real full-book text; overrides any partial samples the
    # extractor derived from sections alone).
    text = book.text_preserved or ""
    n = len(text)
    quality["samples"] = {
        "begin": text[:800],
        "middle": text[max(0, n // 2 - 400) : n // 2 + 400] if n else "",
        "end": text[-800:] if n else "",
    }
    write_jsonl(
        paths["quality"] / "warnings.jsonl",
        [w.model_dump(mode="json") for w in book.warnings],
    )
    write_json(paths["quality"] / "validation_results.json", validation_payload)
    write_json(
        paths["quality"] / "checksums.json",
        {
            "book_id": job.book_id,
            "book_content_hash": book.content_hash,
            "sections": {s.section_id: s.content_hash for s in book.sections},
            "chapters": {c.chapter_id: c.content_hash for c in book.chapters},
        },
    )
    # Single write path for the report: normalize once, and only fall back to
    # the raw (unnormalized) payload if rendering itself fails.
    try:
        write_extraction_quality_report(
            paths["quality"],
            quality,
            book_id=job.book_id,
            metadata=meta,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Extraction quality report normalization failed, writing raw payload: %s", exc)
        write_json(paths["quality"] / "extraction_report.json", quality)

    if not result.success:
        return StageResult(
            stage=StageName.EXTRACT.value,
            book_id=job.book_id,
            status="failed",
            message=result.error or "extraction failed",
            artifacts={"quality": str(paths["quality"] / "extraction_report.json")},
        )

    artifacts: dict[str, str] = {
        "sentences": str(paths["text"] / "sentences.parquet"),
        "quality": str(paths["quality"] / "extraction_report.json"),
    }
    content_hash = getattr(book, "content_hash", None) or ""
    if content_hash:
        from book_analyzer.epub.dedupe import register_content_hash

        primary = register_content_hash(
            ctx.seen_content_hashes,
            book_id=job.book_id,
            content_hash=content_hash,
        )
        if primary and primary != job.book_id:
            meta["duplicate_of"] = primary
            meta["duplicate_reason"] = "identical_content_hash"
            meta["content_hash"] = content_hash
            write_json(paths["meta"] / "book_metadata.json", meta)
            job.meta["duplicate_of"] = primary
            job.meta["duplicate_reason"] = "identical_content_hash"
            rec = {
                "book_id": job.book_id,
                "source_path": str(job.source_path),
                "duplicate_of": primary,
                "reason": "identical_content_hash",
                "source_hash": job.source_hash,
                "content_hash": content_hash,
            }
            ctx.duplicate_records.append(rec)
            artifacts["duplicate_of"] = primary
            logger.warning(
                "Likely duplicate content: %s matches body hash of %s "
                "(flagged; analysis skip controlled by discovery.skip_duplicate_content)",
                job.book_id,
                primary,
            )
            return StageResult(
                stage=StageName.EXTRACT.value,
                book_id=job.book_id,
                status="success",
                message=f"extracted {len(sentences)} sentences; likely duplicate of {primary}",
                artifacts=artifacts,
            )

    return StageResult(
        stage=StageName.EXTRACT.value,
        book_id=job.book_id,
        status="success",
        message=f"extracted {len(sentences)} sentences, {len(chapters)} chapters",
        artifacts=artifacts,
    )


def handle_segment(*, job, config, layout, device, ctx, **_kwargs) -> StageResult:
    """Segmentation is performed during extract; verify artifacts exist."""
    paths = _book_paths(layout, job.book_id)
    required = [
        paths["text"] / "sentences.parquet",
        paths["text"] / "paragraphs.parquet",
        paths["text"] / "chapters.parquet",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        return StageResult(
            stage=StageName.SEGMENT.value,
            book_id=job.book_id,
            status="failed",
            message=f"missing segment artifacts: {missing}",
        )
    return StageResult(
        stage=StageName.SEGMENT.value,
        book_id=job.book_id,
        status="success",
        message="segment artifacts present",
        artifacts={p.name: str(p) for p in required},
    )


# --------------------------------------------------------------------------- analysis handlers


def handle_mechanical(*, job, config, layout, device, ctx, **_kwargs) -> StageResult:
    from book_analyzer.analysis.mechanical import analyze_mechanical

    paths = _book_paths(layout, job.book_id)
    result = analyze_mechanical(
        _sentences_from_parquet(paths["text"]),
        paragraphs=_paragraphs_from_parquet(paths["text"]),
        chapters=_chapters_from_parquet(paths["text"]),
        book_id=job.book_id,
    )
    written = _persist_analysis_result(paths["analysis"], "mechanical", result)
    return StageResult(
        stage=StageName.MECHANICAL.value,
        book_id=job.book_id,
        status="success",
        message="mechanical complete",
        artifacts={f"a{i}": str(p) for i, p in enumerate(written)},
    )


def handle_lexical(*, job, config, layout, device, ctx, **_kwargs) -> StageResult:
    from book_analyzer.analysis.lexical import analyze_lexical

    paths = _book_paths(layout, job.book_id)
    result = analyze_lexical(_sentences_from_parquet(paths["text"]), book_id=job.book_id)
    written = _persist_analysis_result(paths["analysis"], "lexical", result)
    return StageResult(
        stage=StageName.LEXICAL.value,
        book_id=job.book_id,
        status="success",
        message="lexical complete",
        artifacts={f"a{i}": str(p) for i, p in enumerate(written)},
    )


def handle_pos_syntax(*, job, config, layout, device, ctx, **_kwargs) -> StageResult:
    from book_analyzer.analysis.pos_syntax import analyze_pos_syntax

    paths = _book_paths(layout, job.book_id)

    def _load_nlp():
        import spacy

        return spacy.load(config.models.spacy_model)

    nlp = None
    try:
        nlp = ctx.get_or_load_model(f"spacy:{config.models.spacy_model}", _load_nlp)
    except Exception as exc:  # noqa: BLE001
        logger.warning("spaCy shared load failed, falling back: %s", exc)

    result = analyze_pos_syntax(
        _sentences_from_parquet(paths["text"]),
        book_id=job.book_id,
        model_name=config.models.spacy_model,
        nlp=nlp,
    )
    # Split pos/syntax if present
    written = _persist_analysis_result(paths["analysis"], "pos", result)
    if isinstance(result.get("syntax"), pd.DataFrame):
        write_parquet(paths["analysis"] / "syntax.parquet", result["syntax"])
        written.append(paths["analysis"] / "syntax.parquet")
    elif isinstance(result.get("sentence"), pd.DataFrame):
        # Duplicate sentence-level complexity as syntax.parquet for schema
        syn_cols = [
            c
            for c in result["sentence"].columns
            if any(x in c for x in ("dep", "clause", "syntax", "depth", "passive"))
        ]
        if syn_cols:
            cols = ["sentence_id", "chapter_id", "position"] + syn_cols
            cols = [c for c in cols if c in result["sentence"].columns]
            write_parquet(paths["analysis"] / "syntax.parquet", result["sentence"][cols])
            written.append(paths["analysis"] / "syntax.parquet")
    return StageResult(
        stage=StageName.POS_SYNTAX.value,
        book_id=job.book_id,
        status="success",
        message="pos_syntax complete",
        artifacts={f"a{i}": str(p) for i, p in enumerate(written)},
    )


def handle_readability(*, job, config, layout, device, ctx, **_kwargs) -> StageResult:
    from book_analyzer.analysis.readability import analyze_readability

    paths = _book_paths(layout, job.book_id)
    lang_info = _language_info(_load_book_metadata(paths))
    result = analyze_readability(
        _sentences_from_parquet(paths["text"]),
        book_id=job.book_id,
        language=lang_info["language"],
        language_confidence=lang_info["language_confidence"],
        language_status=lang_info["language_status"],
    )
    written = _persist_analysis_result(paths["analysis"], "readability", result, primary_key="book")
    if "book" not in result and isinstance(result.get("sentence"), pd.DataFrame):
        written = _persist_analysis_result(paths["analysis"], "readability", result)
    return StageResult(
        stage=StageName.READABILITY.value,
        book_id=job.book_id,
        status="success",
        message="readability complete",
        artifacts={f"a{i}": str(p) for i, p in enumerate(written)},
    )


def handle_sentiment(*, job, config, layout, device, ctx, **_kwargs) -> StageResult:
    from book_analyzer.analysis.sentiment import analyze_sentiment

    paths = _book_paths(layout, job.book_id)
    lang_info = _language_info(_load_book_metadata(paths))
    result = analyze_sentiment(
        _sentences_from_parquet(paths["text"]),
        book_id=job.book_id,
        smooth_window=config.smoothing.window,
        language=lang_info["language"],
        language_confidence=lang_info["language_confidence"],
        language_status=lang_info["language_status"],
    )
    written = _persist_analysis_result(paths["analysis"], "sentiment", result)
    return StageResult(
        stage=StageName.SENTIMENT.value,
        book_id=job.book_id,
        status="success",
        message="sentiment complete",
        artifacts={f"a{i}": str(p) for i, p in enumerate(written)},
    )


def handle_emotions(*, job, config, layout, device, ctx, **_kwargs) -> StageResult:
    from book_analyzer.analysis.emotion import analyze_emotion
    from book_analyzer.text.language import english_gate

    paths = _book_paths(layout, job.book_id)
    lang_info = _language_info(_load_book_metadata(paths))
    allowed, _reason = english_gate(
        lang_info["language"],
        lang_info["language_confidence"],
        status=lang_info["language_status"],
    )

    def _load_emotion_pipeline():
        from transformers import pipeline as hf_pipeline

        return hf_pipeline(
            "text-classification",
            model=config.models.emotion,
            top_k=None,
            truncation=True,
            device=_hf_pipeline_device(device),
        )

    pipeline = None
    if allowed:
        # Only pay the model-load cost when the language gate passes; a
        # non-English book will be marked unavailable by analyze_emotion below.
        try:
            pipeline = ctx.get_or_load_model(_emotion_model_key(config, device), _load_emotion_pipeline)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Emotion shared load failed, falling back: %s", exc)

    batch_size = device.emotion_batch_size or config.device.emotion_batch_size
    result = analyze_emotion(
        _sentences_from_parquet(paths["text"]),
        book_id=job.book_id,
        model_name=config.models.emotion,
        device=device.device,
        batch_size=batch_size,
        pipeline=pipeline,
        language=lang_info["language"],
        language_confidence=lang_info["language_confidence"],
        language_status=lang_info["language_status"],
    )
    written = _persist_analysis_result(paths["analysis"], "emotions", result)
    return StageResult(
        stage=StageName.EMOTIONS.value,
        book_id=job.book_id,
        status="success",
        message=result.get("meta", {}).get("status", "emotions complete")
        if isinstance(result.get("meta"), dict)
        else "emotions complete",
        artifacts={f"a{i}": str(p) for i, p in enumerate(written)},
    )


def handle_embeddings(*, job, config, layout, device, ctx, **_kwargs) -> StageResult:
    from book_analyzer.analysis.embeddings import EmbeddingEngine

    paths = _book_paths(layout, job.book_id)
    sentences = _sentences_from_parquet(paths["text"])
    paragraphs = _paragraphs_from_parquet(paths["text"])
    chapters = _chapters_from_parquet(paths["text"])
    texts_s = [s.get("text") or "" for s in sentences]
    ids_s = [str(s.get("sentence_id")) for s in sentences]

    def _load_engine():
        return EmbeddingEngine(
            model_name=config.models.embedding,
            device=device,
            batch_size=device.embedding_batch_size or config.device.embedding_batch_size,
        )

    engine = ctx.get_or_load_model(_embed_model_key(config, device), _load_engine)
    artifacts: dict[str, str] = {}
    if not engine.available:
        write_json(
            paths["embeddings"] / "embeddings_status.json",
            {"available": False, "reason": engine.reason},
        )
        return StageResult(
            stage=StageName.EMBEDDINGS.value,
            book_id=job.book_id,
            status="skipped",
            message=engine.reason or "embeddings unavailable",
            artifacts={"status": str(paths["embeddings"] / "embeddings_status.json")},
        )

    result = engine.encode(texts_s, ids=ids_s, level="sentence")
    saved = engine.save_result(result, paths["embeddings"])
    artifacts.update({k: str(v) for k, v in saved.items()})

    if paragraphs:
        p_ids = [str(p.get("paragraph_id")) for p in paragraphs]
        pr = engine.encode(
            [p.get("text") or "" for p in paragraphs],
            ids=p_ids,
            level="paragraph",
        )
        engine.save_result(pr, paths["embeddings"])
    if chapters:
        c_ids = [str(c.get("chapter_id")) for c in chapters]
        cr = engine.encode(
            [c.get("text") or "" for c in chapters],
            ids=c_ids,
            level="chapter",
        )
        engine.save_result(cr, paths["embeddings"])

    # Whole-book embedding: mean-pool sentence vectors (or encode full text).
    if result.available and result.n > 0:
        book_result = engine.embed_book(
            [t for t in texts_s if t],
            book_id=job.book_id,
        )
        engine.save_result(book_result, paths["embeddings"])
    elif chapters:
        book_text = "\n\n".join(c.get("text") or "" for c in chapters)
        book_result = engine.embed_book(book_text, book_id=job.book_id)
        engine.save_result(book_result, paths["embeddings"])

    write_json(
        paths["embeddings"] / "embeddings_status.json",
        {"available": True, "reason": None, **result.to_meta()},
    )
    return StageResult(
        stage=StageName.EMBEDDINGS.value,
        book_id=job.book_id,
        status="success",
        message="embeddings complete",
        artifacts=artifacts,
    )


def handle_topics(*, job, config, layout, device, ctx, **_kwargs) -> StageResult:
    from book_analyzer.analysis.topics import TopicModeler

    paths = _book_paths(layout, job.book_id)
    sentences = _sentences_from_parquet(paths["text"])
    emb_path = paths["embeddings"] / "sentence_embeddings.npy"
    embeddings = None
    if emb_path.exists():
        import numpy as np

        embeddings = np.load(emb_path)
    modeler = TopicModeler(
        backend=config.models.topic_backend,
        config=config.topics,
    )
    topic_result = modeler.fit_book(sentences, embeddings=embeddings)
    result = {
        "sentence": topic_result.assignments,
        "topics": [t.to_dict() for t in topic_result.topics],
        "prevalence_by_chapter": topic_result.prevalence_by_chapter,
        "dynamics": topic_result.dynamics,
        "meta": topic_result.to_meta(),
    }
    written = _persist_analysis_result(paths["analysis"], "topics", result)
    return StageResult(
        stage=StageName.TOPICS.value,
        book_id=job.book_id,
        status="success",
        message=topic_result.reason or "topics complete",
        artifacts={f"a{i}": str(p) for i, p in enumerate(written)},
    )


def handle_entities(*, job, config, layout, device, ctx, **_kwargs) -> StageResult:
    try:
        from book_analyzer.analysis.entities import analyze_entities
    except ImportError as exc:
        return StageResult(
            stage=StageName.ENTITIES.value,
            book_id=job.book_id,
            status="skipped",
            message=f"entities module unavailable: {exc}",
        )
    paths = _book_paths(layout, job.book_id)
    sentiment = _load_analysis_frame(paths["analysis"], "sentiment")
    result = analyze_entities(
        _sentences_from_parquet(paths["text"]),
        book_id=job.book_id,
        spacy_model=config.models.spacy_model,
        sentiment=sentiment,
    )
    written = _persist_analysis_result(paths["analysis"], "entities", result, primary_key="entities")
    if isinstance(result.get("sentence"), pd.DataFrame):
        write_parquet(paths["analysis"] / "entities_sentence.parquet", result["sentence"])
    return StageResult(
        stage=StageName.ENTITIES.value,
        book_id=job.book_id,
        status="success",
        message="entities complete",
        artifacts={f"a{i}": str(p) for i, p in enumerate(written)},
    )


def handle_dialogue(*, job, config, layout, device, ctx, **_kwargs) -> StageResult:
    from book_analyzer.analysis.dialogue import analyze_dialogue

    paths = _book_paths(layout, job.book_id)
    result = analyze_dialogue(_sentences_from_parquet(paths["text"]), book_id=job.book_id)
    written = _persist_analysis_result(paths["analysis"], "dialogue", result)
    return StageResult(
        stage=StageName.DIALOGUE.value,
        book_id=job.book_id,
        status="success",
        message="dialogue complete",
        artifacts={f"a{i}": str(p) for i, p in enumerate(written)},
    )


def handle_pacing(*, job, config, layout, device, ctx, **_kwargs) -> StageResult:
    from book_analyzer.analysis.pacing import analyze_pacing

    paths = _book_paths(layout, job.book_id)
    result = analyze_pacing(
        _sentences_from_parquet(paths["text"]),
        book_id=job.book_id,
        dialogue=_load_analysis_frame(paths["analysis"], "dialogue"),
        syntax=_prefer_frame(
            _load_analysis_frame(paths["analysis"], "syntax"),
            _load_analysis_frame(paths["analysis"], "pos"),
        ),
        sentiment=_load_analysis_frame(paths["analysis"], "sentiment"),
        emotion=_load_analysis_frame(paths["analysis"], "emotions"),
        mechanical=_load_analysis_frame(paths["analysis"], "mechanical"),
        smooth_window=config.smoothing.pacing_window,
    )
    written = _persist_analysis_result(paths["analysis"], "pacing", result)
    return StageResult(
        stage=StageName.PACING.value,
        book_id=job.book_id,
        status="success",
        message="pacing complete",
        artifacts={f"a{i}": str(p) for i, p in enumerate(written)},
    )


def handle_structural_rhythm(*, job, config, layout, device, ctx, **_kwargs) -> StageResult:
    from book_analyzer.analysis.rhythm import analyze_rhythm

    paths = _book_paths(layout, job.book_id)
    result = analyze_rhythm(
        _sentences_from_parquet(paths["text"]),
        book_id=job.book_id,
        dialogue=_load_analysis_frame(paths["analysis"], "dialogue"),
        sentiment=_load_analysis_frame(paths["analysis"], "sentiment"),
        emotion=_load_analysis_frame(paths["analysis"], "emotions"),
        syntax=_prefer_frame(
            _load_analysis_frame(paths["analysis"], "syntax"),
            _load_analysis_frame(paths["analysis"], "pos"),
        ),
        pacing=_load_analysis_frame(paths["analysis"], "pacing"),
    )
    written = _persist_analysis_result(
        paths["analysis"], "structural_rhythm", result, primary_key="trajectory"
    )
    return StageResult(
        stage=StageName.STRUCTURAL_RHYTHM.value,
        book_id=job.book_id,
        status="success",
        message="structural_rhythm complete",
        artifacts={f"a{i}": str(p) for i, p in enumerate(written)},
    )


def handle_change_points(*, job, config, layout, device, ctx, **_kwargs) -> StageResult:
    from book_analyzer.analysis.change_points import analyze_change_points

    paths = _book_paths(layout, job.book_id)
    result = analyze_change_points(
        _sentences_from_parquet(paths["text"]),
        book_id=job.book_id,
        signal_frames={
            "sentiment": _load_analysis_frame(paths["analysis"], "sentiment"),
            "emotion": _load_analysis_frame(paths["analysis"], "emotions"),
            "syntax": _prefer_frame(
                _load_analysis_frame(paths["analysis"], "syntax"),
                _load_analysis_frame(paths["analysis"], "pos"),
            ),
            "dialogue": _load_analysis_frame(paths["analysis"], "dialogue"),
            "pacing": _load_analysis_frame(paths["analysis"], "pacing"),
            "sentence_length": _load_analysis_frame(paths["analysis"], "mechanical"),
        },
    )
    written = _persist_analysis_result(
        paths["analysis"], "change_points", result, primary_key="combined"
    )
    if isinstance(result.get("combined"), pd.DataFrame):
        pass
    elif isinstance(result.get("sentence"), pd.DataFrame):
        written = _persist_analysis_result(paths["analysis"], "change_points", result)
    return StageResult(
        stage=StageName.CHANGE_POINTS.value,
        book_id=job.book_id,
        status="success",
        message="change_points complete",
        artifacts={f"a{i}": str(p) for i, p in enumerate(written)},
    )


def handle_motifs(*, job, config, layout, device, ctx, **_kwargs) -> StageResult:
    try:
        from book_analyzer.analysis.motifs import analyze_motifs
    except ImportError as exc:
        return StageResult(
            stage=StageName.MOTIFS.value,
            book_id=job.book_id,
            status="skipped",
            message=f"motifs unavailable: {exc}",
        )
    paths = _book_paths(layout, job.book_id)
    embeddings = None
    emb_ids = None
    emb_path = paths["embeddings"] / "sentence_embeddings.npy"
    idx_path = paths["embeddings"] / "embedding_index.parquet"
    if emb_path.exists():
        import numpy as np

        embeddings = np.load(emb_path)
        if idx_path.exists():
            idx = read_parquet(idx_path)
            if "level" in idx.columns:
                idx = idx[idx["level"] == "sentence"]
            emb_ids = idx["id"].tolist()
    result = analyze_motifs(
        _sentences_from_parquet(paths["text"]),
        book_id=job.book_id,
        embeddings=embeddings,
        embedding_sentence_ids=emb_ids,
        emotion_sequence=_emotion_sequence(_load_analysis_frame(paths["analysis"], "emotions")),
    )
    write_json(paths["analysis"] / "motifs.json", _jsonable(result))
    return StageResult(
        stage=StageName.MOTIFS.value,
        book_id=job.book_id,
        status="success",
        message="motifs complete",
        artifacts={"motifs": str(paths["analysis"] / "motifs.json")},
    )


def handle_fingerprint(*, job, config, layout, device, ctx, **_kwargs) -> StageResult:
    from book_analyzer.analysis.fingerprint import analyze_fingerprint

    paths = _book_paths(layout, job.book_id)
    analyses = _load_all_analyses(paths["analysis"])

    def _meta_or_frame(stem: str) -> Any:
        meta = analyses.get(f"{stem}_meta")
        if isinstance(meta, dict):
            return meta
        # Rebuild a dict-shaped analysis result from parquet sidecars when possible.
        payload: dict[str, Any] = {}
        for key in ("book", "book_summary", "diversity", "function_words", "style_markers"):
            path = paths["analysis"] / f"{stem}_{key}.parquet"
            if path.exists():
                try:
                    payload[key] = read_parquet(path)
                except Exception:  # noqa: BLE001
                    pass
        primary = _load_analysis_frame(paths["analysis"], stem)
        if primary is not None:
            payload["sentence"] = primary
        return payload or None

    result = analyze_fingerprint(
        _sentences_from_parquet(paths["text"]),
        book_id=job.book_id,
        mechanical=_meta_or_frame("mechanical"),
        lexical=_meta_or_frame("lexical"),
        pos_syntax=_meta_or_frame("pos"),
        sentiment=_meta_or_frame("sentiment"),
        emotion=_meta_or_frame("emotions"),
        dialogue=_meta_or_frame("dialogue"),
        pacing=_meta_or_frame("pacing"),
    )
    write_json(paths["analysis"] / "fingerprint.json", _jsonable(result))
    return StageResult(
        stage=StageName.FINGERPRINT.value,
        book_id=job.book_id,
        status="success",
        message="fingerprint complete",
        artifacts={"fingerprint": str(paths["analysis"] / "fingerprint.json")},
    )


def handle_cognitive_texture(*, job, config, layout, device, ctx, **_kwargs) -> StageResult:
    from book_analyzer.analysis.cognitive import compute_cognitive_texture

    paths = _book_paths(layout, job.book_id)
    # Prefer meta JSON blobs over raw DataFrames to avoid DataFrame truthiness issues.
    analyses: dict[str, Any] = {}
    for path in paths["analysis"].glob("*_meta.json"):
        stem = path.name.replace("_meta.json", "")
        try:
            analyses[stem] = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
    for name in ("fingerprint.json", "motifs.json", "arcs.json"):
        path = paths["analysis"] / name
        if path.exists():
            try:
                analyses[name.replace(".json", "")] = json.loads(path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
    # Attach lightweight book-level frames as dict records when useful
    for stem in ("pos", "lexical", "emotions", "entities"):
        frame = _load_analysis_frame(paths["analysis"], stem)
        book_frame_path = paths["analysis"] / f"{stem}_book.parquet"
        if book_frame_path.exists():
            try:
                analyses[stem] = {"book": read_parquet(book_frame_path)}
            except Exception:  # noqa: BLE001
                pass
        elif frame is not None:
            analyses[stem] = {"sentence": frame}
    result = compute_cognitive_texture(analyses, book_id=job.book_id)
    write_json(paths["analysis"] / "cognitive_texture.json", _jsonable(result))
    return StageResult(
        stage=StageName.COGNITIVE_TEXTURE.value,
        book_id=job.book_id,
        status="success",
        message="cognitive_texture complete",
        artifacts={"cognitive": str(paths["analysis"] / "cognitive_texture.json")},
    )


def handle_book_profile(*, job, config, layout, device, ctx, **_kwargs) -> StageResult:
    paths = _book_paths(layout, job.book_id)
    meta = {}
    if (paths["meta"] / "book_metadata.json").exists():
        meta = json.loads((paths["meta"] / "book_metadata.json").read_text(encoding="utf-8"))
    analyses = _load_all_analyses(paths["analysis"])
    quality = {}
    if (paths["quality"] / "extraction_report.json").exists():
        quality = json.loads((paths["quality"] / "extraction_report.json").read_text(encoding="utf-8"))

    # Book-level mechanical counts. book_metadata.json only ever carries
    # EPUB-declared metadata (title/author/...), never derived word counts, so
    # n_words/n_sentences/... previously stayed null in book_metadata.json and
    # book_profile.json for every book — which in turn made the corpus length
    # chart and written reports show 0/None words.
    # Backfill from the mechanical stage's book-level row here, once it exists.
    book_counts: dict[str, int] = {}
    mech_book = analyses.get("mechanical_book")
    if isinstance(mech_book, pd.DataFrame) and not mech_book.empty:
        row = mech_book.iloc[0]
        for key in ("n_words", "n_sentences", "n_paragraphs", "n_chapters", "n_chars"):
            if key in row.index and pd.notna(row[key]):
                book_counts[key] = int(row[key])
    if book_counts:
        meta = {**meta, **book_counts, "word_count": book_counts.get("n_words", meta.get("word_count"))}
        write_json(paths["meta"] / "book_metadata.json", meta)

    # Arcs
    arcs = {}
    try:
        from book_analyzer.analysis.arcs import analyze_arcs

        trajectories: dict[str, list[float]] = {}
        sent = _load_analysis_frame(paths["analysis"], "sentiment")
        if sent is not None and "compound" in sent.columns:
            trajectories["sentiment"] = sent["compound"].astype(float).tolist()
        emo = _load_analysis_frame(paths["analysis"], "emotions")
        if emo is not None:
            col = "intensity" if "intensity" in emo.columns else None
            if col:
                trajectories["emotion_intensity"] = emo[col].astype(float).tolist()
        pac = _load_analysis_frame(paths["analysis"], "pacing")
        if pac is not None and "pacing_score" in pac.columns:
            trajectories["pacing"] = pac["pacing_score"].astype(float).tolist()
        if trajectories:
            arcs = analyze_arcs(trajectories, book_id=job.book_id)
            write_json(paths["analysis"] / "arcs.json", _jsonable(arcs))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Arc analysis skipped: %s", exc)

    profile = {
        "book_id": job.book_id,
        "metadata": meta,
        # Top-level counts (not just nested in extraction_quality) so
        # consumers like corpus report rebuilding (which reads
        # ``profile.get("n_words")``) find real numbers.
        "n_words": book_counts.get("n_words"),
        "n_sentences": book_counts.get("n_sentences") or quality.get("n_sentences"),
        "n_chapters": book_counts.get("n_chapters") or quality.get("n_chapters"),
        "n_paragraphs": book_counts.get("n_paragraphs") or quality.get("n_paragraphs"),
        "extraction_quality": {
            k: quality.get(k)
            for k in (
                "n_sections",
                "n_sentences",
                "n_chapters",
                "n_paragraphs",
                "n_excluded",
                "success",
                "n_warnings",
                "overall_confidence",
                "structure_status",
                "structure_gate",
            )
        },
        "fingerprint": analyses.get("fingerprint"),
        "cognitive_texture": analyses.get("cognitive_texture"),
        "arcs": arcs,
        "available_analyses": sorted(analyses.keys()),
    }
    # Chapter summaries
    chap = _chapters_from_parquet(paths["text"])
    if chap:
        write_parquet(paths["analysis"] / "chapter_summaries.parquet", pd.DataFrame(chap))

    findings = {
        "book_id": job.book_id,
        "metadata": meta,
        "book_profile": profile,
        "extraction_quality": quality,
        "status": "completed",
        "kind": "findings",
        "interpretation_standard": (
            "Measurements and detected patterns only; "
            "interpretations are labeled and must not be read as authorial intent."
        ),
    }
    # Attach compact book-level metrics
    for stem in ("mechanical", "lexical", "sentiment", "emotions", "pacing", "readability"):
        meta_path = paths["analysis"] / f"{stem}_meta.json"
        if meta_path.exists():
            findings[stem] = json.loads(meta_path.read_text(encoding="utf-8"))

    write_json(paths["analysis"] / "book_profile.json", _jsonable(profile))
    write_json(paths["analysis"] / "findings.json", _jsonable(findings))
    return StageResult(
        stage=StageName.BOOK_PROFILE.value,
        book_id=job.book_id,
        status="success",
        message="book_profile complete",
        artifacts={
            "profile": str(paths["analysis"] / "book_profile.json"),
            "findings": str(paths["analysis"] / "findings.json"),
        },
    )


def handle_book_report(*, job, config, layout, device, ctx, **_kwargs) -> StageResult:
    from book_analyzer.reporting.book_html import write_book_html_report
    from book_analyzer.reporting.written import generate_written_report, write_written_report

    paths = _book_paths(layout, job.book_id)
    findings = {}
    if (paths["analysis"] / "findings.json").exists():
        findings = json.loads((paths["analysis"] / "findings.json").read_text(encoding="utf-8"))
    meta = findings.get("metadata") or {}
    if (paths["meta"] / "book_metadata.json").exists():
        meta = json.loads((paths["meta"] / "book_metadata.json").read_text(encoding="utf-8"))
    profile = findings.get("book_profile") or {}
    if (paths["analysis"] / "book_profile.json").exists():
        profile = json.loads((paths["analysis"] / "book_profile.json").read_text(encoding="utf-8"))
    tables = {}
    for p in paths["analysis"].glob("*.parquet"):
        try:
            tables[p.stem] = read_parquet(p)
        except Exception:  # noqa: BLE001
            continue
    # Anatomy/evidence/figures also need chapter, sentence, and paragraph text
    # from text/, plus fingerprint JSON for the radar chart.
    # Always filter to analysis-ready rows so reports never chart front/back matter.
    for name in ("chapters", "sentences", "paragraphs"):
        p = paths["text"] / f"{name}.parquet"
        if p.exists():
            try:
                tables[name] = _filter_included_frame(read_parquet(p))
            except Exception:  # noqa: BLE001
                continue
    fp_path = paths["analysis"] / "fingerprint.json"
    if fp_path.exists() and "fingerprint" not in findings:
        try:
            findings["fingerprint"] = json.loads(fp_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass

    topics_meta = None
    topics_meta_path = paths["analysis"] / "topics_meta.json"
    if topics_meta_path.exists():
        try:
            topics_meta = json.loads(topics_meta_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            topics_meta = None

    # write_book_html_report also generates the written report internally
    write_book_html_report(
        paths["report"],
        findings,
        metadata=meta,
        book_profile=profile,
        tables=tables,
        topics_meta=topics_meta,
        smoothing_window=config.smoothing.window,
        include_plotlyjs=config.report.include_plotlyjs,
    )
    if config.report.generate_written and not (paths["report"] / "written_report.md").exists():
        report = generate_written_report(
            findings, metadata=meta, book_profile=profile, tables=tables, topics_meta=topics_meta
        )
        write_written_report(report, paths["report"])

    return StageResult(
        stage=StageName.BOOK_REPORT.value,
        book_id=job.book_id,
        status="success",
        message="book report written",
        artifacts={"index": str(paths["report"] / "index.html")},
    )


def _load_all_analyses(analysis_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not analysis_dir.is_dir():
        return out
    for path in analysis_dir.glob("*_meta.json"):
        stem = path.name.replace("_meta.json", "")
        try:
            out[stem] = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
    for name in ("fingerprint.json", "cognitive_texture.json", "motifs.json", "arcs.json", "findings.json", "book_profile.json"):
        path = analysis_dir / name
        if path.exists():
            try:
                out[name.replace(".json", "")] = json.loads(path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
    for path in analysis_dir.glob("*.parquet"):
        try:
            out[path.stem] = read_parquet(path)
        except Exception:  # noqa: BLE001
            continue
    return out


# --------------------------------------------------------------------------- corpus handlers


def handle_corpus_compare(*, job, config, layout, device, ctx, books=None, **_kwargs) -> StageResult:
    try:
        from book_analyzer.corpus.compare import book_features_from_artifacts, compare_corpus
    except ImportError as exc:
        return _corpus_result(
            StageName.CORPUS_COMPARE.value,
            "skipped",
            f"compare unavailable: {exc}",
        )
    import numpy as np

    features = []
    fingerprint_rows = []
    for b in books or []:
        paths = _book_paths(layout, b.book_id)
        n_words = 0
        n_sent = 0
        quality_path = paths["quality"] / "extraction_report.json"
        if quality_path.exists():
            q = json.loads(quality_path.read_text(encoding="utf-8"))
            n_sent = int(q.get("n_sentences") or 0)
        mech = _load_analysis_frame(paths["analysis"], "mechanical")
        if mech is not None and "n_words" in mech.columns:
            n_words = int(mech["n_words"].sum())

        emb = None
        emb_path = paths["embeddings"] / "book_embedding.npy"
        if emb_path.exists():
            emb = np.load(emb_path).reshape(-1)

        fp_vec = None
        fp_path = paths["analysis"] / "fingerprint.json"
        if fp_path.exists():
            fp = json.loads(fp_path.read_text(encoding="utf-8"))
            if isinstance(fp.get("dimensions"), list):
                fp_vec = np.asarray(
                    [float(d.get("value") or 0.0) for d in fp["dimensions"] if isinstance(d, dict)],
                    dtype=float,
                )
            elif isinstance(fp.get("vector"), list) and fp["vector"] and isinstance(fp["vector"][0], dict):
                fp_vec = np.asarray(
                    [float(d.get("value") or d.get("scaled_sqrt") or 0.0) for d in fp["vector"]],
                    dtype=float,
                )
            elif isinstance(fp.get("vector"), list):
                fp_vec = np.asarray([float(v or 0.0) for v in fp["vector"]], dtype=float)
            fingerprint_rows.append(
                {
                    "book_id": b.book_id,
                    **{
                        f"d{i}": float(v)
                        for i, v in enumerate(fp_vec if fp_vec is not None else [])
                    },
                }
            )

        emotion_series = None
        emo = _load_analysis_frame(paths["analysis"], "emotions")
        if emo is not None and "intensity" in emo.columns:
            emotion_series = emo["intensity"].astype(float).tolist()

        pacing_series = None
        pac = _load_analysis_frame(paths["analysis"], "pacing")
        if pac is not None and "pacing_score" in pac.columns:
            pacing_series = pac["pacing_score"].astype(float).tolist()

        features.append(
            book_features_from_artifacts(
                b.book_id,
                embedding=emb,
                fingerprint=fp_vec,
                emotion_series=emotion_series,
                pacing_series=pacing_series,
                n_words=n_words,
                n_sentences=n_sent,
            )
        )

    result = compare_corpus(features)
    corpus = layout.corpus_dir
    corpus.mkdir(parents=True, exist_ok=True)
    comparisons = result.get("comparisons") if isinstance(result, dict) else result.comparisons
    if isinstance(comparisons, pd.DataFrame) and not comparisons.empty:
        cmp = comparisons.copy()
        for col in cmp.columns:
            if cmp[col].dtype == object:
                cmp[col] = cmp[col].map(
                    lambda v: json.dumps(_jsonable(v), ensure_ascii=False)
                    if isinstance(v, (dict, list))
                    else v
                )
        write_parquet(corpus / "book_comparisons.parquet", cmp)
    else:
        write_parquet(corpus / "book_comparisons.parquet", pd.DataFrame())
    if fingerprint_rows:
        write_parquet(corpus / "book_fingerprints.parquet", pd.DataFrame(fingerprint_rows))
    else:
        write_parquet(corpus / "book_fingerprints.parquet", pd.DataFrame(columns=["book_id"]))
    clusters = result.get("clusters") if isinstance(result, dict) else result.clusters
    outliers = result.get("outliers") if isinstance(result, dict) else result.outliers
    neighbors = result.get("nearest_neighbors") if isinstance(result, dict) else result.nearest_neighbors
    write_json(corpus / "clusters.json", _jsonable(clusters))
    write_json(corpus / "outliers.json", _jsonable(outliers))
    write_json(corpus / "nearest_neighbors.json", _jsonable(neighbors))
    meta = result.get("meta") if isinstance(result, dict) else result.to_meta()
    write_json(corpus / "compare_meta.json", _jsonable(meta))
    sim_dir = corpus / "similarity_matrices"
    sim_dir.mkdir(parents=True, exist_ok=True)
    matrices = (
        result.get("similarity_matrices") or result.get("similarity") or {}
        if isinstance(result, dict)
        else (result.similarity_matrices or {})
    )
    for name, matrix in matrices.items():
        if isinstance(matrix, pd.DataFrame):
            write_parquet(sim_dir / f"{name}.parquet", matrix)
    return _corpus_result(
        StageName.CORPUS_COMPARE.value,
        "success",
        f"compared {len(features)} books",
        {"comparisons": str(corpus / "book_comparisons.parquet")},
    )


def handle_corpus_topics(*, job, config, layout, device, ctx, books=None, **_kwargs) -> StageResult:
    corpus = layout.corpus_dir
    corpus.mkdir(parents=True, exist_ok=True)
    rows = []
    for b in books or []:
        meta_path = layout.book_analysis_dir(b.book_id) / "topics_meta.json"
        if meta_path.exists():
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            flat = {"book_id": b.book_id}
            for k, v in data.items():
                if isinstance(v, (dict, list)):
                    flat[k] = json.dumps(_jsonable(v), ensure_ascii=False)
                else:
                    flat[k] = v
            rows.append(flat)
    artifacts: dict[str, str] = {}
    write_parquet(corpus / "topic_comparisons.parquet", pd.DataFrame(rows))
    artifacts["topics"] = str(corpus / "topic_comparisons.parquet")
    return _corpus_result(
        StageName.CORPUS_TOPICS.value,
        "success",
        f"topic comparisons for {len(rows)} books",
        artifacts,
    )


def handle_catalog(*, job, config, layout, device, ctx, books=None, **_kwargs) -> StageResult:
    try:
        from book_analyzer.corpus.catalog import CorpusCatalog
    except ImportError as exc:
        return _corpus_result(StageName.CATALOG.value, "skipped", f"catalog unavailable: {exc}")
    catalog = CorpusCatalog(layout)
    status = catalog.build_from_layout(layout)
    catalog.close()
    return _corpus_result(
        StageName.CATALOG.value,
        "success" if status.available else "failed",
        status.reason or f"catalog at {status.path}",
        {"duckdb": str(status.path or layout.catalog_db)},
    )


def handle_corpus_report(*, job, config, layout, device, ctx, books=None, **_kwargs) -> StageResult:
    """Build the corpus HTML report from existing per-book artifacts.

    Does **not** regenerate per-book reports — those are produced by the
    ``book_report`` stage. Use ``book-analyzer report --rebuild`` when book
    HTML must be rebuilt from saved analysis artifacts.
    """
    from book_analyzer.reporting._util import stringify_metadata
    from book_analyzer.reporting.corpus_html import write_corpus_html_report

    corpus_books: list[dict] = []
    for b in books or []:
        paths = _book_paths(layout, b.book_id)
        meta: dict[str, Any] = {}
        meta_path = paths["meta"] / "book_metadata.json"
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8")) or {}
            except Exception:  # noqa: BLE001
                meta = {}
        quality: dict[str, Any] = {}
        quality_path = paths["quality"] / "extraction_report.json"
        if quality_path.exists():
            try:
                quality = json.loads(quality_path.read_text(encoding="utf-8")) or {}
            except Exception:  # noqa: BLE001
                quality = {}
        profile: dict[str, Any] = {}
        profile_path = paths["analysis"] / "book_profile.json"
        if profile_path.exists():
            try:
                profile = json.loads(profile_path.read_text(encoding="utf-8")) or {}
            except Exception:  # noqa: BLE001
                profile = {}
        duplicate_of = meta.get("duplicate_of") or (b.meta or {}).get("duplicate_of")
        corpus_books.append(
            {
                "book_id": b.book_id,
                "title": stringify_metadata(meta.get("title"), default=b.book_id),
                "author": stringify_metadata(
                    meta.get("author")
                    or meta.get("authors")
                    or meta.get("creator")
                    or meta.get("creators"),
                    default="Unknown",
                ),
                "status": (b.meta or {}).get("status") or meta.get("status") or "completed",
                "extraction_status": quality.get("overall_confidence") or "n/a",
                "n_words": meta.get("word_count") or meta.get("n_words") or profile.get("n_words"),
                "n_chapters": meta.get("n_chapters") or profile.get("n_chapters"),
                "language": stringify_metadata(
                    meta.get("language") or meta.get("detected_language"), default=None
                ),
                "duplicate_of": duplicate_of,
                "source_hash": meta.get("source_hash") or b.source_hash,
                "tags": (["likely_duplicate"] if duplicate_of else []),
            }
        )

    corpus_dir = layout.corpus_dir
    corpus_dir.mkdir(parents=True, exist_ok=True)
    corpus_payload: dict[str, Any] = {
        "title": "Corpus report",
        "books": corpus_books,
        "summary": {"n_books": len(corpus_books)},
        "duplicates": [b for b in corpus_books if b.get("duplicate_of")],
    }
    for name in ("book_comparisons.parquet", "book_fingerprints.parquet"):
        path = corpus_dir / name
        if path.exists():
            try:
                key = "comparisons" if "comparisons" in name else "fingerprints"
                corpus_payload[key] = read_parquet(path)
            except Exception:  # noqa: BLE001
                pass
    for name in ("clusters.json", "outliers.json", "nearest_neighbors.json", "patterns.json", "duplicates.json"):
        path = corpus_dir / name
        if path.exists():
            try:
                corpus_payload[name.replace(".json", "")] = json.loads(path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                pass

    paths_out = write_corpus_html_report(corpus_dir, corpus_payload)
    return _corpus_result(
        StageName.CORPUS_REPORT.value,
        "success",
        "corpus report written",
        {"corpus": str(paths_out.get("corpus_report") or "")},
    )


def build_default_handlers() -> dict[str, Any]:
    """Return the full stage_name → handler mapping."""
    return {
        StageName.EXTRACT.value: handle_extract,
        StageName.SEGMENT.value: handle_segment,
        StageName.MECHANICAL.value: handle_mechanical,
        StageName.LEXICAL.value: handle_lexical,
        StageName.POS_SYNTAX.value: handle_pos_syntax,
        StageName.READABILITY.value: handle_readability,
        StageName.SENTIMENT.value: handle_sentiment,
        StageName.EMOTIONS.value: handle_emotions,
        StageName.EMBEDDINGS.value: handle_embeddings,
        StageName.TOPICS.value: handle_topics,
        StageName.ENTITIES.value: handle_entities,
        StageName.DIALOGUE.value: handle_dialogue,
        StageName.PACING.value: handle_pacing,
        StageName.STRUCTURAL_RHYTHM.value: handle_structural_rhythm,
        StageName.CHANGE_POINTS.value: handle_change_points,
        StageName.MOTIFS.value: handle_motifs,
        StageName.FINGERPRINT.value: handle_fingerprint,
        StageName.COGNITIVE_TEXTURE.value: handle_cognitive_texture,
        StageName.BOOK_PROFILE.value: handle_book_profile,
        StageName.BOOK_REPORT.value: handle_book_report,
        StageName.CORPUS_COMPARE.value: handle_corpus_compare,
        StageName.CORPUS_TOPICS.value: handle_corpus_topics,
        StageName.CATALOG.value: handle_catalog,
        StageName.CORPUS_REPORT.value: handle_corpus_report,
    }
