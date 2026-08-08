"""Stage handlers that wire extraction and analysis into the pipeline runner.

Each handler receives ``job``, ``config``, ``layout``, ``device``, and ``ctx``
(and ``books`` for corpus stages). Handlers persist artifacts under the book
output layout and return :class:`StageResult`.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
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
                    "char_start": para.char_start,
                    "char_end": para.char_end,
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
                        "char_start": sent.char_start,
                        "char_end": sent.char_end,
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


def _resolved_embedding_model(config: Any, *, language: str | None = None, language_status: str | None = None) -> str:
    from book_analyzer.analysis.embedding_policy import resolve_embedding_model

    return resolve_embedding_model(
        config.models.embedding,
        prefer_multilingual=bool(getattr(config.models, "prefer_multilingual_embeddings", True)),
        book_language=language,
        book_language_status=language_status,
    )


def _embed_model_key(config: Any, device: DeviceInfo, model_name: str | None = None) -> str:
    name = model_name or config.models.embedding
    return f"embed:{name}:{device.sentence_transformers_device}"


def _stage_status_from_result(result: dict[str, Any] | None) -> tuple[str, str]:
    """Map analysis-module meta.status to StageResult.status + message."""
    meta = (result or {}).get("meta") if isinstance(result, dict) else None
    if not isinstance(meta, dict):
        return "success", "complete"
    st = meta.get("status")
    reason = meta.get("reason") or meta.get("message") or meta.get("limitation")
    if st in ("unavailable", "empty"):
        return "unavailable", str(reason or st)
    if st in ("partial", "ok_with_failures", "ok_with_limitations", "truncated"):
        return "partial", str(reason or st)
    if st == "failed":
        return "failed", str(reason or "failed")
    # topics uses available=False without status
    if meta.get("available") is False and st is None:
        return "unavailable", str(reason or "unavailable")
    return "success", str(reason or "complete")


# --------------------------------------------------------------------------- extract / segment


def _build_model_manifest(config: Any, device: DeviceInfo) -> dict[str, Any]:
    """Rich, network-free provenance snapshot of every model-backed analysis.

    Resolves revisions from the local Hugging Face cache (never the network)
    and records installed package versions, device, and the batch-size /
    truncation parameters each stage will actually use, so a run's outputs
    can be traced back to exactly what produced them.
    """
    from book_analyzer.analysis._provenance import (
        package_versions,
        resolve_model_revision,
    )

    return {
        "models": config.model_names(),
        "device": device.device,
        "schema_version": getattr(config, "schema_version", "1.0.0"),
        "package_versions": package_versions(
            [
                "transformers",
                "torch",
                "sentence-transformers",
                "spacy",
                "bertopic",
                "scikit-learn",
            ]
        ),
        "provenance": {
            "embeddings": {
                "model_name": config.models.embedding,
                "model_revision": resolve_model_revision(config.models.embedding),
                "device": device.sentence_transformers_device,
                "batch_size": device.embedding_batch_size,
            },
            "emotions": {
                "model_name": config.models.emotion,
                "model_revision": resolve_model_revision(config.models.emotion),
                "device": device.device,
                "batch_size": device.emotion_batch_size,
                "truncation": True,
            },
            "pos_syntax": {
                "model_name": config.models.spacy_model,
                "device": "cpu",
            },
            "entities": {
                "model_name": config.models.spacy_model,
                "device": "cpu",
            },
            "topics": {
                "backend": config.models.topic_backend,
                "embedding_model_name": config.models.embedding,
                "embedding_model_revision": resolve_model_revision(config.models.embedding),
            },
        },
    }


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
    result = extract_book(
        job.source_path, run_id=ctx.run_id, config=ext_cfg, book_id=job.book_id
    )
    book = result.book
    # book_id was passed into extract_book so unit IDs share the job prefix;
    # keep a defensive reassignment for any residual mismatch.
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
        _build_model_manifest(config, device),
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
    status, detail = _stage_status_from_result(result)
    return StageResult(
        stage=StageName.MECHANICAL.value,
        book_id=job.book_id,
        status=status,  # type: ignore[arg-type]
        message=f"mechanical {detail}" if detail else "mechanical complete",
        artifacts={f"a{i}": str(p) for i, p in enumerate(written)},
    )


def handle_lexical(*, job, config, layout, device, ctx, **_kwargs) -> StageResult:
    from book_analyzer.analysis.lexical import analyze_lexical

    paths = _book_paths(layout, job.book_id)
    result = analyze_lexical(_sentences_from_parquet(paths["text"]), book_id=job.book_id)
    written = _persist_analysis_result(paths["analysis"], "lexical", result)
    status, detail = _stage_status_from_result(result)
    return StageResult(
        stage=StageName.LEXICAL.value,
        book_id=job.book_id,
        status=status,  # type: ignore[arg-type]
        message=f"lexical {detail}" if detail else "lexical complete",
        artifacts={f"a{i}": str(p) for i, p in enumerate(written)},
    )


def handle_pos_syntax(*, job, config, layout, device, ctx, **_kwargs) -> StageResult:
    from book_analyzer.analysis.pos_syntax import analyze_pos_syntax
    from book_analyzer.text.language import english_gate

    paths = _book_paths(layout, job.book_id)
    lang_info = _language_info(_load_book_metadata(paths))
    allowed, reason = english_gate(
        lang_info["language"],
        lang_info["language_confidence"],
        status=lang_info["language_status"],
    )
    if not allowed:
        # The spaCy model configured here is English-only; never run it on
        # non-English text and report it as an "ok" measurement.
        result: dict[str, Any] = {
            "meta": {
                "kind": "measurement",
                "status": "unavailable",
                "book_id": job.book_id,
                "reason": reason,
            }
        }
        written = _persist_analysis_result(paths["analysis"], "pos", result)
        status, detail = _stage_status_from_result(result)
        return StageResult(
            stage=StageName.POS_SYNTAX.value,
            book_id=job.book_id,
            status=status,  # type: ignore[arg-type]
            message=f"pos_syntax {detail}" if detail else "pos_syntax complete",
            artifacts={f"a{i}": str(p) for i, p in enumerate(written)},
        )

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
    status, detail = _stage_status_from_result(result)
    return StageResult(
        stage=StageName.POS_SYNTAX.value,
        book_id=job.book_id,
        status=status,  # type: ignore[arg-type]
        message=f"pos_syntax {detail}" if detail else "pos_syntax complete",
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
    status, detail = _stage_status_from_result(result)
    return StageResult(
        stage=StageName.READABILITY.value,
        book_id=job.book_id,
        status=status,  # type: ignore[arg-type]
        message=f"readability {detail}" if detail else "readability complete",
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
    status, detail = _stage_status_from_result(result)
    return StageResult(
        stage=StageName.SENTIMENT.value,
        book_id=job.book_id,
        status=status,  # type: ignore[arg-type]
        message=f"sentiment {detail}" if detail else "sentiment complete",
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
    status, detail = _stage_status_from_result(result)
    return StageResult(
        stage=StageName.EMOTIONS.value,
        book_id=job.book_id,
        status=status,  # type: ignore[arg-type]
        message=f"emotions {detail}" if detail else "emotions complete",
        artifacts={f"a{i}": str(p) for i, p in enumerate(written)},
    )


def handle_embeddings(*, job, config, layout, device, ctx, **_kwargs) -> StageResult:
    from book_analyzer.analysis.embedding_policy import model_is_multilingual
    from book_analyzer.analysis.embeddings import EmbeddingEngine

    paths = _book_paths(layout, job.book_id)
    lang_info = _language_info(_load_book_metadata(paths))
    model_name = _resolved_embedding_model(
        config,
        language=lang_info.get("language"),
        language_status=lang_info.get("language_status"),
    )
    sentences = _sentences_from_parquet(paths["text"])
    paragraphs = _paragraphs_from_parquet(paths["text"])
    chapters = _chapters_from_parquet(paths["text"])
    texts_s = [s.get("text") or "" for s in sentences]
    ids_s = [str(s.get("sentence_id")) for s in sentences]

    def _load_engine():
        return EmbeddingEngine(
            model_name=model_name,
            device=device,
            batch_size=device.embedding_batch_size or config.device.embedding_batch_size,
        )

    engine = ctx.get_or_load_model(_embed_model_key(config, device, model_name), _load_engine)
    artifacts: dict[str, str] = {}
    if not engine.available:
        write_json(
            paths["embeddings"] / "embeddings_status.json",
            {"available": False, "reason": engine.reason},
        )
        return StageResult(
            stage=StageName.EMBEDDINGS.value,
            book_id=job.book_id,
            status="unavailable",  # type: ignore[arg-type]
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
        {
            "available": True,
            "reason": None,
            **result.to_meta(),
            "resolved_model_name": model_name,
            "configured_model_name": config.models.embedding,
            "prefer_multilingual_embeddings": bool(
                getattr(config.models, "prefer_multilingual_embeddings", True)
            ),
            "model_is_multilingual": model_is_multilingual(model_name),
            "language": lang_info.get("language"),
            "language_status": lang_info.get("language_status"),
        },
    )
    return StageResult(
        stage=StageName.EMBEDDINGS.value,
        book_id=job.book_id,
        status="success",
        message=f"embeddings complete ({model_name})",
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
    lang_info = _language_info(_load_book_metadata(paths))
    topic_embed_model = (
        _resolved_embedding_model(
            config,
            language=lang_info.get("language"),
            language_status=lang_info.get("language_status"),
        )
        if embeddings is not None
        else None
    )
    modeler = TopicModeler(
        backend=config.models.topic_backend,
        config=config.topics,
        embedding_model_name=topic_embed_model,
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
    status, detail = _stage_status_from_result(result)
    return StageResult(
        stage=StageName.TOPICS.value,
        book_id=job.book_id,
        status=status,  # type: ignore[arg-type]
        message=f"topics {detail}" if detail else "topics complete",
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
    from book_analyzer.text.language import english_gate

    paths = _book_paths(layout, job.book_id)
    lang_info = _language_info(_load_book_metadata(paths))
    allowed, reason = english_gate(
        lang_info["language"],
        lang_info["language_confidence"],
        status=lang_info["language_status"],
    )
    if not allowed:
        # The configured spaCy model is English-only; never run English NER
        # on non-English text and report it as a confident measurement.
        result: dict[str, Any] = {
            "meta": {
                "kind": "measurement",
                "status": "unavailable",
                "book_id": job.book_id,
                "reason": reason,
            }
        }
        written = _persist_analysis_result(paths["analysis"], "entities", result, primary_key="entities")
        status, detail = _stage_status_from_result(result)
        return StageResult(
            stage=StageName.ENTITIES.value,
            book_id=job.book_id,
            status=status,  # type: ignore[arg-type]
            message=f"entities {detail}" if detail else "entities complete",
            artifacts={f"a{i}": str(p) for i, p in enumerate(written)},
        )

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
    status, detail = _stage_status_from_result(result)
    return StageResult(
        stage=StageName.ENTITIES.value,
        book_id=job.book_id,
        status=status,  # type: ignore[arg-type]
        message=f"entities {detail}" if detail else "entities complete",
        artifacts={f"a{i}": str(p) for i, p in enumerate(written)},
    )


def handle_dialogue(*, job, config, layout, device, ctx, **_kwargs) -> StageResult:
    from book_analyzer.analysis.dialogue import analyze_dialogue

    paths = _book_paths(layout, job.book_id)
    result = analyze_dialogue(_sentences_from_parquet(paths["text"]), book_id=job.book_id)
    written = _persist_analysis_result(paths["analysis"], "dialogue", result)
    status, detail = _stage_status_from_result(result)
    return StageResult(
        stage=StageName.DIALOGUE.value,
        book_id=job.book_id,
        status=status,  # type: ignore[arg-type]
        message=f"dialogue {detail}" if detail else "dialogue complete",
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
    status, detail = _stage_status_from_result(result)
    return StageResult(
        stage=StageName.PACING.value,
        book_id=job.book_id,
        status=status,  # type: ignore[arg-type]
        message=f"pacing {detail}" if detail else "pacing complete",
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
    status, detail = _stage_status_from_result(result)
    return StageResult(
        stage=StageName.STRUCTURAL_RHYTHM.value,
        book_id=job.book_id,
        status=status,  # type: ignore[arg-type]
        message=f"structural_rhythm {detail}" if detail else "structural_rhythm complete",
        artifacts={f"a{i}": str(p) for i, p in enumerate(written)},
    )


def handle_change_points(*, job, config, layout, device, ctx, **_kwargs) -> StageResult:
    from book_analyzer.analysis.change_points import analyze_change_points

    paths = _book_paths(layout, job.book_id)
    signal_frames = {
        "sentiment": _load_analysis_frame(paths["analysis"], "sentiment"),
        "emotion": _load_analysis_frame(paths["analysis"], "emotions"),
        "syntax": _prefer_frame(
            _load_analysis_frame(paths["analysis"], "syntax"),
            _load_analysis_frame(paths["analysis"], "pos"),
        ),
        "dialogue": _load_analysis_frame(paths["analysis"], "dialogue"),
        "pacing": _load_analysis_frame(paths["analysis"], "pacing"),
        "sentence_length": _load_analysis_frame(paths["analysis"], "mechanical"),
    }
    signals_missing = [
        name
        for name, frame in signal_frames.items()
        if frame is None or getattr(frame, "empty", False)
    ]
    result = analyze_change_points(
        _sentences_from_parquet(paths["text"]),
        book_id=job.book_id,
        signal_frames=signal_frames,
    )
    meta = result.get("meta")
    if signals_missing and isinstance(meta, dict):
        # Some upstream signal (e.g. an English-gated analysis on a
        # non-English book) never produced a frame; the change-point result
        # is real but based on fewer signals than a full run would use.
        meta["signals_missing"] = signals_missing
        if meta.get("status") == "ok":
            meta["status"] = "partial"
            meta.setdefault(
                "reason", f"missing signal frame(s): {', '.join(signals_missing)}"
            )
    written = _persist_analysis_result(
        paths["analysis"], "change_points", result, primary_key="combined"
    )
    if isinstance(result.get("combined"), pd.DataFrame):
        pass
    elif isinstance(result.get("sentence"), pd.DataFrame):
        written = _persist_analysis_result(paths["analysis"], "change_points", result)
    status, detail = _stage_status_from_result(result)
    return StageResult(
        stage=StageName.CHANGE_POINTS.value,
        book_id=job.book_id,
        status=status,  # type: ignore[arg-type]
        message=f"change_points {detail}" if detail else "change_points complete",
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
    status, detail = _stage_status_from_result(result)
    return StageResult(
        stage=StageName.MOTIFS.value,
        book_id=job.book_id,
        status=status,  # type: ignore[arg-type]
        message=f"motifs {detail}" if detail else "motifs complete",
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
    status, detail = _stage_status_from_result(result)
    return StageResult(
        stage=StageName.FINGERPRINT.value,
        book_id=job.book_id,
        status=status,  # type: ignore[arg-type]
        message=f"fingerprint {detail}" if detail else "fingerprint complete",
        artifacts={"fingerprint": str(paths["analysis"] / "fingerprint.json")},
    )


def handle_cognitive_texture(*, job, config, layout, device, ctx, **_kwargs) -> StageResult:
    from book_analyzer.analysis.cognitive import compute_cognitive_texture

    paths = _book_paths(layout, job.book_id)
    analysis_dir = paths["analysis"]
    # Prefer meta JSON blobs over raw DataFrames to avoid DataFrame truthiness issues.
    analyses: dict[str, Any] = {}
    for path in analysis_dir.glob("*_meta.json"):
        stem = path.name.replace("_meta.json", "")
        try:
            analyses[stem] = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
    for name in ("fingerprint.json", "motifs.json", "arcs.json"):
        path = analysis_dir / name
        if path.exists():
            try:
                analyses[name.replace(".json", "")] = json.loads(path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue

    # Attach lightweight book-level frames as dict records when useful. "pos" and
    # "entities" have real ``_book.parquet`` sidecars (their analyzers return a
    # "book" key); fall back to the sentence frame otherwise.
    for stem in ("pos", "entities"):
        book_frame_path = analysis_dir / f"{stem}_book.parquet"
        if book_frame_path.exists():
            try:
                analyses[stem] = {"book": read_parquet(book_frame_path)}
                continue
            except Exception:  # noqa: BLE001
                pass
        frame = _load_analysis_frame(analysis_dir, stem)
        if frame is not None:
            analyses[stem] = {"sentence": frame}

    # Lexical diversity (mattr/mtld/ttr/hapax_ratio) never lands in a bare
    # "lexical.parquet" — analyze_lexical has no top-level "sentence" frame, only
    # the "diversity" sidecar — so cognitive._nested(analyses["lexical"], "diversity")
    # always saw nothing without this.
    lex_div_path = analysis_dir / "lexical_diversity.parquet"
    if lex_div_path.exists():
        try:
            analyses["lexical"] = {"diversity": read_parquet(lex_div_path)}
        except Exception:  # noqa: BLE001
            pass

    # emotion.py's book-level summary is persisted under the "book_summary" key
    # (emotions_book_summary.parquet), not "emotions_book.parquet".
    emo_summary_path = analysis_dir / "emotions_book_summary.parquet"
    if emo_summary_path.exists():
        try:
            analyses["emotions"] = {"book_summary": read_parquet(emo_summary_path)}
        except Exception:  # noqa: BLE001
            pass
    else:
        emo_frame = _load_analysis_frame(analysis_dir, "emotions")
        if emo_frame is not None:
            analyses["emotions"] = {"sentence": emo_frame}

    # Bare mechanical sentence frame (n_words) drives the sentence_variability
    # component; the previous handler never attached "mechanical" at all.
    mech_frame = _load_analysis_frame(analysis_dir, "mechanical")
    if mech_frame is not None:
        analyses["mechanical"] = mech_frame

    # Topics: topics.parquet holds the per-sentence assignments (the "sentence"
    # primary key of the topics analyzer's result is the assignments frame);
    # the chapter-level shares live in the prevalence sidecar. _topic_mixture
    # looks for either.
    topics_payload: dict[str, Any] = {}
    topics_frame = _load_analysis_frame(analysis_dir, "topics")
    if topics_frame is not None:
        topics_payload["assignments"] = topics_frame
    topics_prevalence_path = analysis_dir / "topics_prevalence_by_chapter.parquet"
    if topics_prevalence_path.exists():
        try:
            topics_payload["prevalence_by_chapter"] = read_parquet(topics_prevalence_path)
        except Exception:  # noqa: BLE001
            pass
    if topics_payload:
        analyses["topics"] = topics_payload

    # Semantic drift over sentence embeddings feeds semantic_change_rate.
    emb_path = paths["embeddings"] / "sentence_embeddings.npy"
    if emb_path.exists():
        try:
            import numpy as np

            from book_analyzer.analysis.embeddings import semantic_drift

            embeddings = np.load(emb_path)
            if embeddings.size and embeddings.shape[0] >= 2:
                drift = semantic_drift(embeddings)
                analyses["semantic_drift"] = drift
                write_json(analysis_dir / "semantic_drift.json", _jsonable(drift))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Semantic drift computation skipped: %s", exc)

    result = compute_cognitive_texture(analyses, book_id=job.book_id)
    write_json(paths["analysis"] / "cognitive_texture.json", _jsonable(result))
    status, detail = _stage_status_from_result(result)
    return StageResult(
        stage=StageName.COGNITIVE_TEXTURE.value,
        book_id=job.book_id,
        status=status,  # type: ignore[arg-type]
        message=f"cognitive_texture {detail}" if detail else "cognitive_texture complete",
        artifacts={"cognitive": str(paths["analysis"] / "cognitive_texture.json")},
    )


def _structural_rhythm_findings(analysis_dir: Path) -> dict[str, Any]:
    """Assemble a compact ``structural_rhythm`` findings blob for written.py.

    ``analyze_rhythm``'s DataFrame-valued keys are persisted as
    ``structural_rhythm_{key}.parquet`` sidecars (see ``_persist_analysis_result``),
    not inlined into ``structural_rhythm_meta.json``. written.py's pacing
    section looks for ``cycles`` / ``buildup_release`` / ``dense_sparse`` /
    ``irregular_sections`` keys directly on ``findings["structural_rhythm"]``.
    """
    out: dict[str, Any] = {}
    meta_path = analysis_dir / "structural_rhythm_meta.json"
    if meta_path.exists():
        try:
            blob = json.loads(meta_path.read_text(encoding="utf-8"))
            inner = blob.get("meta") if isinstance(blob.get("meta"), dict) else blob
            if isinstance(inner, dict):
                out.update(inner)
        except Exception:  # noqa: BLE001
            pass
    for sidecar_key, findings_key in (
        ("cycles", "cycles"),
        ("buildup_release", "buildup_release"),
        ("dense_sparse_alternation", "dense_sparse"),
        ("irregular_sections", "irregular_sections"),
        ("chapter_shapes", "chapter_shapes"),
        ("symmetry", "symmetry"),
        ("profile", "profile"),
    ):
        path = analysis_dir / f"structural_rhythm_{sidecar_key}.parquet"
        if not path.exists():
            continue
        try:
            frame = read_parquet(path)
        except Exception:  # noqa: BLE001
            continue
        if frame is not None and not frame.empty:
            out[findings_key] = frame.to_dict(orient="records")
    return out


def _safe_float(value: Any) -> float | None:
    try:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _maybe_json(value: Any) -> Any:
    """Undo the JSON-stringification ``sanitize_frame_for_parquet`` applies to
    dict cells (e.g. change_points' ``signal_indices`` / ``component_deltas``).

    Plain string-list columns (e.g. ``signals``) are NOT stringified by
    ``sanitize_frame_for_parquet`` and can round-trip through parquet as a
    NumPy array rather than a Python list — never treat the result with
    truthiness (``value or default``); always check ``is None`` explicitly.
    """
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (TypeError, ValueError):
            return value
    if hasattr(value, "tolist") and not isinstance(value, (dict, list)):
        try:
            return value.tolist()
        except Exception:  # noqa: BLE001
            return value
    return value


def _cross_signal_findings(analysis_dir: Path, *, max_items: int = 10) -> list[dict[str, Any]]:
    """Synthesize ``cross_signal_findings`` from detected multi-signal change points.

    written.py's cross-signal section has a primary path that reads
    ``findings["cross_signal_findings"]`` directly (richer than its raw-table
    fallback): each item should carry contributing signals, effect sizes, and
    sentence IDs so the written report can cite a source interval rather than
    only a single change-point index.
    """
    combined = _load_analysis_frame(analysis_dir, "change_points")
    if combined is None or combined.empty or "importance" not in combined.columns:
        return []

    individual_path = analysis_dir / "change_points_individual.parquet"
    idx_lookup: dict[int, dict[str, Any]] = {}
    if individual_path.exists():
        try:
            individual = read_parquet(individual_path)
        except Exception:  # noqa: BLE001
            individual = None
        if individual is not None and not individual.empty and "index" in individual.columns:
            for _, row in individual.drop_duplicates("index").iterrows():
                try:
                    idx_lookup[int(row["index"])] = {
                        "sentence_id": row.get("sentence_id"),
                        "position": row.get("position"),
                    }
                except (TypeError, ValueError):
                    continue

    important = combined[combined["importance"] == "important"]
    if important.empty:
        # No point cleared the density-capped "important" bar; still surface the
        # strongest multi-signal agreements so the section is not empty.
        fallback = combined[combined["importance"] == "combined"]
        if "strength" in fallback.columns:
            fallback = fallback.sort_values("strength", ascending=False)
        important = fallback.head(max_items)
    else:
        important = important.head(max_items)

    out: list[dict[str, Any]] = []
    for _, row in important.iterrows():
        signals = _maybe_json(row.get("signals"))
        if signals is None:
            signals = []
        elif not isinstance(signals, list):
            signals = [signals]
        signal_indices = _maybe_json(row.get("signal_indices"))
        if not isinstance(signal_indices, dict):
            signal_indices = {}
        component_deltas = _maybe_json(row.get("component_deltas"))
        if not isinstance(component_deltas, dict):
            component_deltas = {}
        flat_idxs = sorted(
            {
                int(i)
                for idxs in (signal_indices.values() if isinstance(signal_indices, dict) else [])
                for i in (idxs if isinstance(idxs, list) else [])
            }
        )
        interval = None
        if flat_idxs:
            lo = idx_lookup.get(flat_idxs[0])
            hi = idx_lookup.get(flat_idxs[-1])
            if lo or hi:
                interval = {
                    "start_sentence_id": (lo or {}).get("sentence_id"),
                    "end_sentence_id": (hi or {}).get("sentence_id"),
                    "start_position": (lo or {}).get("position"),
                    "end_position": (hi or {}).get("position"),
                }
        chapter_id = row.get("chapter_id")
        sentence_id = row.get("sentence_id")
        out.append(
            {
                "kind": "cross_signal_finding",
                "sentence_id": sentence_id,
                "passage_id": sentence_id,
                "chapter_id": chapter_id if pd.notna(chapter_id) else None,
                "position": _safe_float(row.get("position")),
                "signals": signals,
                "n_signals": row.get("n_signals"),
                "effect_sizes": component_deltas,
                "strength": _safe_float(row.get("strength")),
                "importance": row.get("importance"),
                "source_interval": interval,
                "description": row.get("explanation"),
            }
        )
    return out


def _disabled_analyses_and_limitations(
    analysis_dir: Path,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Collect language-gated/unavailable analyses and their stated limitations.

    Stages gated off by ``english_gate`` (or otherwise empty) write a
    ``{stem}_meta.json`` whose status is ``"unavailable"``/``"empty"``/``"skipped"``
    (either at top level for hand-written gate meta, or nested under a
    ``"meta"`` key for analyzer results persisted via
    ``_persist_analysis_result``).
    """
    disabled: list[dict[str, Any]] = []
    limitations: list[str] = []
    for meta_path in sorted(analysis_dir.glob("*_meta.json")):
        stem = meta_path.name.replace("_meta.json", "")
        try:
            blob = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(blob, dict):
            continue
        inner = blob.get("meta") if isinstance(blob.get("meta"), dict) else blob
        if not isinstance(inner, dict):
            continue
        status = inner.get("status")
        if status in ("unavailable", "empty", "skipped"):
            disabled.append(
                {
                    "analysis": stem,
                    "status": status,
                    "reason": inner.get("reason") or inner.get("message"),
                }
            )
        lim = inner.get("limitations") or blob.get("limitations")
        if isinstance(lim, str) and lim not in limitations:
            limitations.append(lim)
        elif isinstance(lim, list):
            for item in lim:
                if isinstance(item, str) and item not in limitations:
                    limitations.append(item)
    return disabled, limitations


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

    # Arcs. Pass sentence-level DataFrames (with sentence_id) plus the raw
    # sentence records rather than bare `.tolist()` trajectories, so
    # analyze_arcs's ``_trajectories_from_frames`` can ID-join each signal onto
    # the sentence sequence (arcs.py) instead of truncating/padding by
    # position whenever a signal's frame is a different length than another.
    arcs = {}
    try:
        from book_analyzer.analysis.arcs import analyze_arcs

        sent_units = _sentences_from_parquet(paths["text"])
        sentiment_df = _load_analysis_frame(paths["analysis"], "sentiment")
        emotion_df = _load_analysis_frame(paths["analysis"], "emotions")
        pacing_df = _load_analysis_frame(paths["analysis"], "pacing")
        syntax_df = _prefer_frame(
            _load_analysis_frame(paths["analysis"], "syntax"),
            _load_analysis_frame(paths["analysis"], "pos"),
        )
        dialogue_df = _load_analysis_frame(paths["analysis"], "dialogue")
        if sent_units and any(
            df is not None and not df.empty
            for df in (sentiment_df, emotion_df, pacing_df, syntax_df, dialogue_df)
        ):
            arcs = analyze_arcs(
                sent_units,
                sentiment=sentiment_df,
                emotion=emotion_df,
                pacing=pacing_df,
                syntax=syntax_df,
                dialogue=dialogue_df,
                book_id=job.book_id,
            )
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

    # Written reports (written.py) read several analyses straight off the
    # findings blob rather than off `tables`; wire them in explicitly so the
    # primary paths (not just parquet-table fallbacks) have data.
    if arcs:
        findings["arcs"] = arcs
    if analyses.get("fingerprint") is not None:
        findings["fingerprint"] = analyses["fingerprint"]
    rhythm = _structural_rhythm_findings(paths["analysis"])
    if rhythm:
        findings["structural_rhythm"] = rhythm
    motifs_json = analyses.get("motifs")
    if isinstance(motifs_json, dict) and isinstance(motifs_json.get("motifs"), list):
        findings["motifs"] = motifs_json["motifs"]
    elif isinstance(motifs_json, list):
        findings["motifs"] = motifs_json
    semantic_drift_path = paths["analysis"] / "semantic_drift.json"
    if semantic_drift_path.exists():
        try:
            findings["semantic_drift"] = json.loads(semantic_drift_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass
    cross_signal = _cross_signal_findings(paths["analysis"])
    if cross_signal:
        findings["cross_signal_findings"] = cross_signal
    disabled, limitations = _disabled_analyses_and_limitations(paths["analysis"])
    if disabled:
        findings["disabled_analyses"] = disabled
    if limitations:
        findings["limitations"] = limitations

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

# Length-sensitive; excluded from the cross-book stylistic axis (MATTR is
# retained in its place). See TopicModeler/fingerprint docs for rationale.
_FINGERPRINT_EXCLUDE_DIMS = frozenset({"lexical_ttr"})

# Universal POS tagset, used to build a fixed-length POS-proportion slice of
# the lexical comparison vector (zero-filled when a tag never occurred).
_CANONICAL_POS_TAGS = (
    "ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN",
    "NUM", "PART", "PRON", "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X",
)

# Per-book document cap for the shared corpus topic fit. A fixed cap (not a
# proportional share) so one long book cannot dominate the fit and short
# books simply contribute everything they have.
_CORPUS_TOPIC_MAX_CHAPTER_DOCS = 80
_CORPUS_TOPIC_MAX_SENTENCE_DOCS = 300


def _fingerprint_dims_for_book(
    analysis_dir: Path,
    *,
    language: str | None = None,
    language_status: str | None = None,
    language_confidence: float | None = None,
) -> dict[str, float] | None:
    """Load a book's stylistic fingerprint as a name→value dict.

    Reads the ``dimensions`` list persisted by ``analyze_fingerprint``
    (``[{dimension, value, source, documentation, available, kind}, ...]``).
    Unavailable/non-finite dimensions and :data:`_FINGERPRINT_EXCLUDE_DIMS`
    are omitted (not coerced to 0) so cross-book alignment happens by name
    with real gaps, not fabricated values.

    For non-English books, English-lexicon / spaCy / VADER / English-emotion
    dimensions are dropped even if a finite value was stored (e.g. near-zero
    English function-word rate on French text).
    """
    from book_analyzer.corpus.validity import LANGUAGE_DEPENDENT_FINGERPRINT_DIMS
    from book_analyzer.text.language import english_gate

    fp_path = analysis_dir / "fingerprint.json"
    if not fp_path.exists():
        return None
    try:
        fp = json.loads(fp_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    dims = fp.get("dimensions")
    if not isinstance(dims, list):
        return None
    english_ok, _ = english_gate(
        language,
        language_confidence,
        status=language_status,
    )
    out: dict[str, float] = {}
    for d in dims:
        if not isinstance(d, dict):
            continue
        name = d.get("dimension") or d.get("name")
        if not name or name in _FINGERPRINT_EXCLUDE_DIMS:
            continue
        if not english_ok and str(name) in LANGUAGE_DEPENDENT_FINGERPRINT_DIMS:
            continue
        value = d.get("value")
        if value is None:
            continue
        try:
            fv = float(value)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(fv):
            continue
        out[str(name)] = fv
    return out or None


def _lexical_vector_for_book(
    analysis_dir: Path,
    *,
    language: str | None = None,
    language_status: str | None = None,
    language_confidence: float | None = None,
) -> dict[str, float] | None:
    """Fixed-vocabulary English function-word + POS-proportion vector.

    The function-word list and default spaCy model are English-oriented.
    Non-English books must not receive a finite lexical similarity score
    built from near-zero English function-word hits (missing ≠ measured zero).
    Returns ``None`` when the language gate fails or neither artifact exists.
    """
    from book_analyzer.analysis.lexical import FUNCTION_WORDS
    from book_analyzer.text.language import english_gate

    allowed, _reason = english_gate(
        language,
        language_confidence,
        status=language_status,
    )
    if not allowed:
        return None

    vec: dict[str, float] = {f"fw_{w}": 0.0 for w in sorted(FUNCTION_WORDS)}
    for tag in _CANONICAL_POS_TAGS:
        vec[f"pos_{tag}"] = 0.0
    have_fw = False
    have_pos = False

    fw_path = analysis_dir / "lexical_function_words.parquet"
    if fw_path.exists():
        try:
            fw = read_parquet(fw_path)
        except Exception:  # noqa: BLE001
            fw = None
        if fw is not None and not fw.empty and "function_word" in fw.columns and "proportion" in fw.columns:
            for _, row in fw.iterrows():
                key = f"fw_{row['function_word']}"
                if key in vec:
                    vec[key] = float(row["proportion"])
            have_fw = True

    pos_path = analysis_dir / "pos_book.parquet"
    if pos_path.exists():
        try:
            pos_book = read_parquet(pos_path)
        except Exception:  # noqa: BLE001
            pos_book = None
        if pos_book is not None and not pos_book.empty:
            row = pos_book.iloc[0]
            for tag in _CANONICAL_POS_TAGS:
                col = f"pos_{tag}_prop"
                if col in row.index and pd.notna(row[col]):
                    vec[f"pos_{tag}"] = float(row[col])
            have_pos = True

    # Require POS for a full English lexical profile. Function-word-only
    # vectors with zero-filled POS would invent "measured zero" tag shares.
    if not (have_fw and have_pos):
        return None
    return vec


def _axis_availability(matrices: dict[str, pd.DataFrame]) -> dict[str, dict[str, int]]:
    """Count off-diagonal pairs with a real (non-NaN) score per resemblance axis."""
    out: dict[str, dict[str, int]] = {}
    for name, mat in matrices.items():
        if not isinstance(mat, pd.DataFrame) or mat.empty:
            out[name] = {"n_pairs_available": 0, "n_pairs_total": 0}
            continue
        n = len(mat.index)
        total = n * (n - 1) // 2
        avail = 0
        if n > 1:
            arr = mat.to_numpy(dtype=np.float64)
            iu = np.triu_indices(n, k=1)
            avail = int(np.isfinite(arr[iu]).sum())
        out[name] = {"n_pairs_available": avail, "n_pairs_total": total}
    return out


def _stratified_sample_indices(n: int, k: int) -> list[int]:
    """Evenly spaced indices across ``range(n)`` spanning the whole document arc.

    Equal per-book *caps* (not proportional sampling) are the point: every
    book is limited to at most ``k`` documents regardless of length, so one
    long book cannot dominate a shared corpus-level fit. Short books simply
    contribute everything they have.
    """
    if k <= 0 or n <= 0:
        return []
    if n <= k:
        return list(range(n))
    seen: set[int] = set()
    out: list[int] = []
    for p in np.linspace(0, n - 1, num=k):
        i = int(round(p))
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def _aligned_embeddings(embeddings_dir: Path, level: str, ids: Sequence[str]) -> np.ndarray | None:
    """Look up precomputed ``{level}_embeddings.npy`` rows for *ids*, in order.

    Returns ``None`` (never a partially-filled array) when the embeddings or
    index are missing, malformed, or any requested id cannot be resolved —
    callers should fall back to text-based topic fitting in that case.
    """
    emb_path = embeddings_dir / f"{level}_embeddings.npy"
    idx_path = embeddings_dir / "embedding_index.parquet"
    if not ids or not emb_path.exists() or not idx_path.exists():
        return None
    try:
        arr = np.load(emb_path)
        idx_df = read_parquet(idx_path)
    except Exception:  # noqa: BLE001
        return None
    if idx_df is None or idx_df.empty or "level" not in idx_df.columns:
        return None
    idx_df = idx_df[idx_df["level"] == level]
    if idx_df.empty or "row" not in idx_df.columns or "id" not in idx_df.columns:
        return None
    row_by_id = {str(r): int(row) for r, row in zip(idx_df["id"], idx_df["row"])}
    rows: list[int] = []
    for doc_id in ids:
        r = row_by_id.get(doc_id)
        if r is None or r >= arr.shape[0]:
            return None
        rows.append(r)
    try:
        return arr[rows]
    except Exception:  # noqa: BLE001
        return None


def _corpus_topic_docs_for_book(
    book_id: str, paths: dict[str, Path]
) -> tuple[list[dict[str, Any]], np.ndarray | None, dict[str, Any]]:
    """Sample chapter (preferred) or sentence documents for the shared topic fit.

    Chapters are preferred because they are coherent, human-authored units;
    when a book has fewer than two usable chapters, falls back to a
    stratified sentence sample so very short/malformed books still
    contribute something. Returns ``(docs, aligned_embeddings_or_none,
    sampling_info)``; *sampling_info* feeds ``corpus_topic_model_meta.json``.
    """
    chapters = [c for c in _chapters_from_parquet(paths["text"]) if (c.get("text") or "").strip()]
    if len(chapters) >= 2:
        idx = _stratified_sample_indices(len(chapters), _CORPUS_TOPIC_MAX_CHAPTER_DOCS)
        sampled = [chapters[i] for i in idx]
        docs = [
            {
                "doc_id": f"{book_id}::chapter::{c.get('chapter_id')}",
                "text": c.get("text") or "",
                "book_id": book_id,
            }
            for c in sampled
        ]
        emb = _aligned_embeddings(
            paths["embeddings"], "chapter", [str(c.get("chapter_id")) for c in sampled]
        )
        return docs, emb, {
            "book_id": book_id,
            "sampling_unit": "chapter",
            "n_available": len(chapters),
            "n_sampled": len(sampled),
            "embeddings_used": emb is not None,
        }

    sentences = [s for s in _sentences_from_parquet(paths["text"]) if (s.get("text") or "").strip()]
    if not sentences:
        return [], None, {
            "book_id": book_id,
            "sampling_unit": "none",
            "n_available": 0,
            "n_sampled": 0,
            "embeddings_used": False,
        }
    idx = _stratified_sample_indices(len(sentences), _CORPUS_TOPIC_MAX_SENTENCE_DOCS)
    sampled = [sentences[i] for i in idx]
    docs = [
        {
            "doc_id": f"{book_id}::sentence::{s.get('sentence_id')}",
            "text": s.get("text") or "",
            "book_id": book_id,
        }
        for s in sampled
    ]
    emb = _aligned_embeddings(
        paths["embeddings"], "sentence", [str(s.get("sentence_id")) for s in sampled]
    )
    return docs, emb, {
        "book_id": book_id,
        "sampling_unit": "sentence",
        "n_available": len(sentences),
        "n_sampled": len(sampled),
        "embeddings_used": emb is not None,
    }


def handle_corpus_compare(*, job, config, layout, device, ctx, books=None, **_kwargs) -> StageResult:
    try:
        from book_analyzer.corpus.compare import (
            book_features_from_artifacts,
            compare_corpus,
            zscore_by_name,
        )
    except ImportError as exc:
        return _corpus_result(
            StageName.CORPUS_COMPARE.value,
            "skipped",
            f"compare unavailable: {exc}",
        )

    book_list = list(books or [])
    corpus_dir = layout.corpus_dir
    corpus_dir.mkdir(parents=True, exist_ok=True)

    # Pass 1: raw fingerprint dims per book, so z-scoring below is aligned by
    # *name* across the whole corpus (not by position on whichever book's
    # dims happened to be enumerated first). Language-dependent dims are
    # dropped for non-English books before alignment.
    raw_fp_by_book: dict[str, dict[str, float]] = {}
    lang_by_book: dict[str, dict[str, Any]] = {}
    for b in book_list:
        paths = _book_paths(layout, b.book_id)
        lang_info = _language_info(_load_book_metadata(paths))
        lang_by_book[b.book_id] = lang_info
        dims = _fingerprint_dims_for_book(
            paths["analysis"],
            language=lang_info.get("language"),
            language_status=lang_info.get("language_status"),
            language_confidence=lang_info.get("language_confidence"),
        )
        if dims:
            raw_fp_by_book[b.book_id] = dims
    fp_names, normalized_fp_by_book = (
        zscore_by_name(raw_fp_by_book) if raw_fp_by_book else ([], {})
    )

    # Shared topic histograms (if the corpus_topics stage produced one).
    topic_hist_df = None
    topic_hist_path = corpus_dir / "topic_histograms.parquet"
    if topic_hist_path.exists():
        try:
            topic_hist_df = read_parquet(topic_hist_path)
        except Exception:  # noqa: BLE001
            topic_hist_df = None
    topic_cols = (
        [c for c in topic_hist_df.columns if c.startswith("topic_")]
        if isinstance(topic_hist_df, pd.DataFrame)
        else []
    )

    features = []
    fingerprint_rows = []
    fingerprint_norm_rows = []
    for b in book_list:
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

        lang_info = lang_by_book.get(b.book_id) or _language_info(_load_book_metadata(paths))

        emb = None
        emb_path = paths["embeddings"] / "book_embedding.npy"
        if emb_path.exists():
            emb = np.load(emb_path).reshape(-1)
        emb_meta_path = paths["embeddings"] / "embeddings_status.json"
        emb_model = None
        emb_multilingual = None
        if emb_meta_path.exists():
            try:
                emb_meta = json.loads(emb_meta_path.read_text(encoding="utf-8"))
                emb_model = emb_meta.get("resolved_model_name") or emb_meta.get("model_name")
                emb_multilingual = emb_meta.get("model_is_multilingual")
            except Exception:  # noqa: BLE001
                emb_meta = {}
        else:
            emb_meta = {}

        raw_dims = raw_fp_by_book.get(b.book_id)
        norm_vec = normalized_fp_by_book.get(b.book_id)
        fp_vec = np.asarray(norm_vec, dtype=np.float64) if norm_vec is not None else None
        if raw_dims:
            fingerprint_rows.append({"book_id": b.book_id, **{f"fp_{k}": v for k, v in raw_dims.items()}})
        if norm_vec is not None and fp_names:
            fingerprint_norm_rows.append(
                {"book_id": b.book_id, **{f"fp_{k}": float(v) for k, v in zip(fp_names, norm_vec)}}
            )

        emotion_series = None
        emo = _load_analysis_frame(paths["analysis"], "emotions")
        if emo is not None and "intensity" in emo.columns:
            emotion_series = emo["intensity"].astype(float).tolist()

        pacing_series = None
        pacing_components: list[str] = []
        pac = _load_analysis_frame(paths["analysis"], "pacing")
        if pac is not None and "pacing_score" in pac.columns:
            pacing_series = pac["pacing_score"].astype(float).tolist()
        pac_meta_path = paths["analysis"] / "pacing_meta.json"
        if pac_meta_path.exists():
            try:
                pac_meta = json.loads(pac_meta_path.read_text(encoding="utf-8"))
                weights_used = pac_meta.get("weights_used") or {}
                if isinstance(weights_used, dict):
                    pacing_components = sorted(weights_used.keys())
            except Exception:  # noqa: BLE001
                pacing_components = []

        lexical_vec = _lexical_vector_for_book(
            paths["analysis"],
            language=lang_info.get("language"),
            language_status=lang_info.get("language_status"),
            language_confidence=lang_info.get("language_confidence"),
        )

        topic_shares = None
        topic_emb_model = None
        if isinstance(topic_hist_df, pd.DataFrame) and topic_cols:
            row = topic_hist_df[topic_hist_df["book_id"].astype(str) == str(b.book_id)]
            if not row.empty:
                r = row.iloc[0]
                topic_shares = {c: (float(r[c]) if pd.notna(r[c]) else 0.0) for c in topic_cols}
        topic_meta_path = corpus_dir / "corpus_topic_model_meta.json"
        if topic_meta_path.exists():
            try:
                topic_emb_model = json.loads(topic_meta_path.read_text(encoding="utf-8")).get(
                    "embedding_model_name"
                )
            except Exception:  # noqa: BLE001
                topic_emb_model = None

        from book_analyzer.analysis.embedding_policy import model_is_multilingual

        features.append(
            book_features_from_artifacts(
                b.book_id,
                embedding=emb,
                fingerprint=fp_vec,
                fingerprint_dim_names=fp_names if fp_vec is not None else None,
                topic_shares=topic_shares,
                emotion_series=emotion_series,
                pacing_series=pacing_series,
                lexical=lexical_vec,
                n_words=n_words,
                n_sentences=n_sent,
                extra_meta={
                    "language": lang_info.get("language"),
                    "language_status": lang_info.get("language_status"),
                    "embedding_model": emb_model,
                    "embedding_english_only": bool(
                        emb_model and not (
                            emb_multilingual
                            if emb_multilingual is not None
                            else model_is_multilingual(str(emb_model))
                        )
                    ),
                    "topic_embedding_model": topic_emb_model or emb_model,
                    "lexical_supported": lexical_vec is not None,
                    "pacing_components_used": pacing_components,
                },
            )
        )

    result = compare_corpus(features)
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
        write_parquet(corpus_dir / "book_comparisons.parquet", cmp)
    else:
        write_parquet(corpus_dir / "book_comparisons.parquet", pd.DataFrame())

    if fingerprint_rows:
        write_parquet(corpus_dir / "book_fingerprints.parquet", pd.DataFrame(fingerprint_rows))
    else:
        write_parquet(corpus_dir / "book_fingerprints.parquet", pd.DataFrame(columns=["book_id"]))
    if fingerprint_norm_rows:
        write_parquet(corpus_dir / "fingerprint_normalized.parquet", pd.DataFrame(fingerprint_norm_rows))
    else:
        write_parquet(corpus_dir / "fingerprint_normalized.parquet", pd.DataFrame(columns=["book_id"]))

    clusters = result.get("clusters") if isinstance(result, dict) else result.clusters
    outliers = result.get("outliers") if isinstance(result, dict) else result.outliers
    neighbors = result.get("nearest_neighbors") if isinstance(result, dict) else result.nearest_neighbors
    write_json(corpus_dir / "clusters.json", _jsonable(clusters))
    write_json(corpus_dir / "outliers.json", _jsonable(outliers))
    write_json(corpus_dir / "nearest_neighbors.json", _jsonable(neighbors))

    matrices = (
        result.get("similarity_matrices") or result.get("similarity") or {}
        if isinstance(result, dict)
        else (result.similarity_matrices or {})
    )
    meta = result.get("meta") if isinstance(result, dict) else result.to_meta()
    if isinstance(meta, dict):
        meta["axis_availability"] = _axis_availability(matrices)
        meta["fingerprint_normalization"] = {
            "excluded_dimensions": sorted(_FINGERPRINT_EXCLUDE_DIMS),
            "reason": (
                "Length-sensitive dimensions are excluded from the stylistic axis; "
                "lexical_mattr (length-resistant) is used in place of raw lexical_ttr."
            ),
            "method": (
                "Each named dimension is z-scored across books that reported it "
                "(sklearn StandardScaler); dimensions unavailable for a book stay "
                "NaN rather than 0, and the cosine comparison only uses dims both "
                "books actually have (pairwise-complete)."
            ),
            "dimension_names": fp_names,
        }
    write_json(corpus_dir / "compare_meta.json", _jsonable(meta))

    sim_dir = corpus_dir / "similarity_matrices"
    sim_dir.mkdir(parents=True, exist_ok=True)
    for name, matrix in matrices.items():
        if isinstance(matrix, pd.DataFrame):
            write_parquet(sim_dir / f"{name}.parquet", matrix)
    return _corpus_result(
        StageName.CORPUS_COMPARE.value,
        "success",
        f"compared {len(features)} books",
        {"comparisons": str(corpus_dir / "book_comparisons.parquet")},
    )


def handle_corpus_topics(*, job, config, layout, device, ctx, books=None, **_kwargs) -> StageResult:
    """Fit ONE shared corpus-level topic model so per-book topic ids are comparable.

    Samples chapter documents (preferred) or a stratified sentence sample per
    book under an equal per-book cap, fits :meth:`TopicModeler.fit_corpus` on
    the pooled documents (each carrying its ``book_id``), then aggregates the
    resulting assignments back into a per-book share vector over the *same*
    shared topic catalog — so a 3-chapter novella and an 80-chapter epic get
    directly comparable, equal-length topic histograms.
    """
    from book_analyzer.analysis.topics import TopicModeler, prevalence_by_chapter

    corpus_dir = layout.corpus_dir
    corpus_dir.mkdir(parents=True, exist_ok=True)
    book_list = list(books or [])

    all_docs: list[dict[str, Any]] = []
    all_embeddings: list[np.ndarray] = []
    embeddings_usable = True
    sampling_info: list[dict[str, Any]] = []

    for b in book_list:
        paths = _book_paths(layout, b.book_id)
        docs, emb, info = _corpus_topic_docs_for_book(b.book_id, paths)
        sampling_info.append(info)
        if not docs:
            continue
        if emb is not None and emb.shape[0] == len(docs):
            all_embeddings.append(np.asarray(emb, dtype=np.float64))
        else:
            embeddings_usable = False
        all_docs.extend(docs)

    n_books_with_docs = sum(1 for info in sampling_info if info.get("n_sampled"))
    artifacts: dict[str, str] = {}

    def _write_unavailable(reason: str, status: str = "unavailable") -> StageResult:
        write_json(
            corpus_dir / "corpus_topics.json",
            {"available": False, "backend": None, "reason": reason, "topics": []},
        )
        write_parquet(corpus_dir / "topic_histograms.parquet", pd.DataFrame(columns=["book_id"]))
        write_parquet(
            corpus_dir / "topic_comparisons.parquet",
            pd.DataFrame(columns=["book_a", "book_b", "topic_overlap"]),
        )
        write_json(
            corpus_dir / "corpus_topic_model_meta.json",
            {
                "available": False,
                "backend": None,
                "reason": reason,
                "n_docs": len(all_docs),
                "n_books_total": len(book_list),
                "n_books_with_docs": n_books_with_docs,
                "per_book_sampling": sampling_info,
                "limitations": [reason],
            },
        )
        artifacts["corpus_topics"] = str(corpus_dir / "corpus_topics.json")
        return _corpus_result(StageName.CORPUS_TOPICS.value, status, reason, artifacts)

    if n_books_with_docs < 2 or len(all_docs) < 2:
        return _write_unavailable(
            f"too few books with sampleable text ({n_books_with_docs}) for a shared corpus topic model"
        )

    embeddings_array: np.ndarray | None = None
    if embeddings_usable and all_embeddings:
        try:
            candidate = np.concatenate(all_embeddings, axis=0)
            if candidate.shape[0] == len(all_docs):
                embeddings_array = candidate
        except Exception:  # noqa: BLE001
            embeddings_array = None

    modeler = TopicModeler(
        backend=config.models.topic_backend,
        config=config.topics,
        embedding_model_name=config.models.embedding if embeddings_array is not None else None,
    )
    docs_df = pd.DataFrame(all_docs)
    topic_result = modeler.fit_corpus(
        docs_df,
        embeddings=embeddings_array,
        text_key="text",
        id_key="doc_id",
        chapter_key="book_id",
    )

    catalog = [t.to_dict() for t in topic_result.topics]
    topic_ids = sorted(t.topic_id for t in topic_result.topics)
    book_ids_in_fit = sorted({d["book_id"] for d in all_docs})

    if not topic_ids:
        reason = topic_result.reason or "topic model produced no confident topics for this sample"
        write_json(
            corpus_dir / "corpus_topics.json",
            {"available": topic_result.available, "backend": topic_result.backend, "reason": reason, "topics": []},
        )
        write_parquet(
            corpus_dir / "topic_histograms.parquet", pd.DataFrame({"book_id": book_ids_in_fit})
        )
        write_parquet(
            corpus_dir / "topic_comparisons.parquet",
            pd.DataFrame(columns=["book_a", "book_b", "topic_overlap"]),
        )
        write_json(
            corpus_dir / "corpus_topic_model_meta.json",
            {
                "available": topic_result.available,
                "backend": topic_result.backend,
                "n_topics": 0,
                "n_docs": len(all_docs),
                "n_books_total": len(book_list),
                "n_books_with_docs": n_books_with_docs,
                "per_book_sampling": sampling_info,
                "reason": reason,
                "limitations": [reason],
            },
        )
        artifacts["corpus_topics"] = str(corpus_dir / "corpus_topics.json")
        status = "unavailable" if not topic_result.available else "partial"
        return _corpus_result(StageName.CORPUS_TOPICS.value, status, reason, artifacts)

    # Aggregate assignments back to a per-book share vector in the shared
    # topic space. ``chapter_key="book_id"`` above means the assignment
    # frame's "chapter_id" column already holds each doc's book_id, so the
    # existing per-chapter prevalence aggregation doubles as per-book
    # aggregation here — no separate transform-new-docs path needed.
    prevalence = prevalence_by_chapter(topic_result.assignments)
    prevalence = prevalence.rename(columns={"chapter_id": "book_id"})
    prevalence = prevalence[prevalence["topic_id"] >= 0].copy()

    topic_cols = [f"topic_{tid}" for tid in topic_ids]
    if not prevalence.empty:
        wide = prevalence.pivot_table(index="book_id", columns="topic_id", values="share", fill_value=0.0)
    else:
        wide = pd.DataFrame(index=pd.Index([], name="book_id"))
    wide = wide.reindex(index=book_ids_in_fit, columns=topic_ids, fill_value=0.0)
    wide.columns = topic_cols
    wide = wide.reset_index()
    write_parquet(corpus_dir / "topic_histograms.parquet", wide)

    write_json(
        corpus_dir / "corpus_topics.json",
        {
            "available": True,
            "backend": topic_result.backend,
            "n_topics": len(catalog),
            "topics": catalog,
        },
    )

    # Real book-vs-book topic overlap (Bhattacharyya coefficient over the
    # shared-space share vectors) — kept under the legacy filename, but now
    # backed by the actual shared model instead of a per-book meta dump.
    overlap_rows = []
    for i in range(len(book_ids_in_fit)):
        for j in range(i + 1, len(book_ids_in_fit)):
            a_id, b_id = book_ids_in_fit[i], book_ids_in_fit[j]
            va = wide.loc[wide["book_id"] == a_id, topic_cols].to_numpy(dtype=np.float64).ravel()
            vb = wide.loc[wide["book_id"] == b_id, topic_cols].to_numpy(dtype=np.float64).ravel()
            overlap = float(np.sum(np.sqrt(np.clip(va, 0, None) * np.clip(vb, 0, None))))
            overlap_rows.append({"book_a": a_id, "book_b": b_id, "topic_overlap": overlap})
    write_parquet(
        corpus_dir / "topic_comparisons.parquet",
        pd.DataFrame(overlap_rows, columns=["book_a", "book_b", "topic_overlap"]),
    )

    limitations = []
    if embeddings_array is None:
        limitations.append(
            "chapter/sentence embeddings were unavailable or inconsistent across the "
            "sampled documents; fell back to TF-IDF features for the shared fit"
        )
    skipped_books = [info["book_id"] for info in sampling_info if not info.get("n_sampled")]
    if skipped_books:
        limitations.append(f"no sampleable chapter/sentence text for: {', '.join(skipped_books)}")
    if topic_result.meta.get("weak_evidence") or topic_result.meta.get("short_input"):
        limitations.append(topic_result.reason or "weak evidence for confident topics")

    write_json(
        corpus_dir / "corpus_topic_model_meta.json",
        {
            "available": True,
            "backend": topic_result.backend,
            "n_topics": len(catalog),
            "n_docs": len(all_docs),
            "n_books_total": len(book_list),
            "n_books_with_docs": n_books_with_docs,
            "books_without_docs": skipped_books,
            "per_book_sampling": sampling_info,
            "sampling_strategy": (
                f"Chapter documents preferred (cap {_CORPUS_TOPIC_MAX_CHAPTER_DOCS}/book, evenly "
                "spaced across the book so the whole arc is represented); books without "
                f"usable chapters fall back to a stratified sentence sample (cap "
                f"{_CORPUS_TOPIC_MAX_SENTENCE_DOCS}/book). The cap is the same for every book "
                "regardless of length so one long book cannot dominate the shared fit, and "
                "short books simply contribute everything they have."
            ),
            "limitations": limitations,
            "reason": topic_result.reason,
        },
    )

    artifacts.update(
        {
            "corpus_topics": str(corpus_dir / "corpus_topics.json"),
            "topic_histograms": str(corpus_dir / "topic_histograms.parquet"),
            "topic_comparisons": str(corpus_dir / "topic_comparisons.parquet"),
        }
    )
    status = "partial" if limitations else "success"
    message = (
        f"shared corpus topic model fit on {len(all_docs)} docs across "
        f"{n_books_with_docs} books ({len(catalog)} topics)"
    )
    if limitations:
        message = f"{message}; limitations: {'; '.join(limitations)}"
    return _corpus_result(StageName.CORPUS_TOPICS.value, status, message, artifacts)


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
    for name in (
        "clusters.json",
        "outliers.json",
        "nearest_neighbors.json",
        "patterns.json",
        "duplicates.json",
        "compare_meta.json",
    ):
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
