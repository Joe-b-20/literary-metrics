"""Pipeline runner: per-book stages + corpus stage with resume/force/isolation.

Handlers for individual analysis stages are registered by name. Missing
handlers are recorded as skipped so the skeleton can run before every module
is wired.
"""

from __future__ import annotations

import platform
import random
import sys
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from book_analyzer import __schema_version__, __version__
from book_analyzer.config import AppConfig, load_config
from book_analyzer.errors import failure_record
from book_analyzer.logging_utils import get_logger, log_progress, setup_logging
from book_analyzer.models.identifiers import file_hash, make_run_id
from book_analyzer.persistence.cache import StageCache, build_cache_key, hash_inputs
from book_analyzer.persistence.io import append_jsonl, write_json
from book_analyzer.persistence.paths import OutputLayout, ensure_book_layout, ensure_layout
from book_analyzer.pipeline.device import DeviceInfo, release_cuda_memory, resolve_device
from book_analyzer.pipeline.stages import (
    BOOK_STAGES,
    CORPUS_STAGES,
    StageName,
    StageResult,
    StageSpec,
    get_stage,
    stages_enabled_by_config,
)

logger = get_logger(__name__)

StageFn = Callable[..., StageResult]

# Statuses that satisfy a StageSpec.depends_on requirement. ``partial`` and
# ``unavailable`` count as satisfied so downstream stages (e.g. change_points
# depending on sentiment/emotions) can still run in degraded form instead of
# cascade-skipping whenever an upstream analysis was gated off or incomplete.
_OK_DEP_STATUSES = frozenset({"success", "cached", "partial", "unavailable"})

# Marker statuses that permit a relaxed cache-hit check (no artifact_globs
# existence requirement) on resume, since these stages may legitimately
# persist fewer/other artifacts than a fully-successful run would.
_RELAXED_CACHE_STATUSES = frozenset({"partial", "unavailable"})


class BookFilterError(ValueError):
    """Raised when ``--book`` filters match no discovered books."""


def apply_global_seed(seed: int) -> None:
    """Seed Python ``random``, NumPy, and (when present) torch / sklearn helpers."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    try:
        # sklearn has no process-global seed; pin the legacy random_state helper.
        from sklearn.utils import check_random_state

        check_random_state(seed)
    except ImportError:
        pass


@dataclass
class BookJob:
    """One book queued for analysis."""

    book_id: str
    source_path: Path
    source_hash: str
    meta: dict[str, Any] = field(default_factory=dict)


def filter_book_jobs(
    books: Sequence[BookJob],
    book_filter: str | Sequence[str] | None,
) -> list[BookJob]:
    """Case-insensitive book filter. Raises :class:`BookFilterError` on zero matches."""
    if not book_filter:
        return list(books)
    if isinstance(book_filter, str):
        raw = [book_filter]
    else:
        raw = list(book_filter)
    wanted = {w.strip().lower() for w in raw if str(w).strip()}
    if not wanted:
        return list(books)

    selected: list[BookJob] = []
    for book in books:
        haystacks = {
            book.book_id.lower(),
            book.source_path.name.lower(),
            book.source_path.stem.lower(),
            str(book.source_path).lower(),
        }
        if any(w in haystacks for w in wanted):
            selected.append(book)
            continue
        if any(any(w in h for h in haystacks) for w in wanted):
            selected.append(book)

    if not selected:
        raise BookFilterError(
            f"No books matched filter {sorted(wanted)!r}. "
            "Pass a book_id, EPUB filename, stem, or path substring."
        )
    return selected


@dataclass
class RunContext:
    """Shared state for a pipeline run."""

    run_id: str
    config: AppConfig
    layout: OutputLayout
    device: DeviceInfo
    cache: StageCache
    resume: bool
    force: bool
    handlers: dict[str, StageFn] = field(default_factory=dict)
    started_at: float = field(default_factory=time.time)
    results: list[StageResult] = field(default_factory=list)
    failures: list[dict[str, Any]] = field(default_factory=list)
    # Shared heavy models loaded once per run (emotion pipeline, embedder, spaCy, …).
    shared_models: dict[str, Any] = field(default_factory=dict)
    # content_hash → first book_id (for mid-run duplicate detection after extract)
    seen_content_hashes: dict[str, str] = field(default_factory=dict)
    duplicate_records: list[dict[str, Any]] = field(default_factory=list)

    def register(self, stage: str, fn: StageFn) -> None:
        self.handlers[stage] = fn

    def get_or_load_model(self, key: str, factory):
        """Return a cached model instance, creating it with *factory* on miss."""
        if key not in self.shared_models:
            self.shared_models[key] = factory()
        return self.shared_models[key]


class PipelineRunner:
    """Orchestrate book + corpus stages with caching and failure isolation."""

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        config_path: Path | str | None = None,
        overrides: dict[str, Any] | None = None,
        resume: bool = False,
        force: bool = False,
        handlers: Mapping[str, StageFn] | None = None,
    ) -> None:
        self.config = config or load_config(config_path, overrides=overrides)
        apply_global_seed(self.config.seeds.global_seed)
        setup_logging(
            self.config.logging.level,
            json_logs=self.config.logging.json_logs,
        )
        self.layout = ensure_layout(self.config.output.dir)
        self.device = resolve_device(
            self.config.device.device,
            embedding_batch_size=self.config.device.embedding_batch_size,
            emotion_batch_size=self.config.device.emotion_batch_size,
            nlp_batch_size=self.config.device.nlp_batch_size,
        )
        self.resume = resume or (self.config.cache.resume_by_default and not force)
        self.force = force
        self.ctx = RunContext(
            run_id=make_run_id(),
            config=self.config,
            layout=self.layout,
            device=self.device,
            cache=StageCache(self.layout),
            resume=self.resume,
            force=self.force,
            handlers=dict(handlers or {}),
        )
        logger.info(
            "Pipeline ready run_id=%s device=%s resume=%s force=%s seed=%s",
            self.ctx.run_id,
            self.device.device,
            self.resume,
            self.force,
            self.config.seeds.global_seed,
        )

    def register_handler(self, stage: str, fn: StageFn) -> None:
        self.ctx.register(stage, fn)

    def register_handlers(self, mapping: Mapping[str, StageFn]) -> None:
        for stage, fn in mapping.items():
            self.register_handler(stage, fn)

    # ------------------------------------------------------------------ run --

    def run(
        self,
        books: Sequence[BookJob],
        *,
        book_filter: str | Sequence[str] | None = None,
        skip_corpus: bool = False,
    ) -> dict[str, Any]:
        """Run enabled stages for selected books, then corpus stages."""
        selected = filter_book_jobs(books, book_filter)

        from book_analyzer.epub.dedupe import dedupe_book_jobs, write_duplicates_artifact

        dedupe = dedupe_book_jobs(
            selected,
            skip_duplicates=bool(self.config.discovery.skip_duplicate_content),
        )
        selected = list(dedupe.kept)
        self.ctx.duplicate_records.extend(d.to_dict() for d in dedupe.duplicates)
        if dedupe.duplicates:
            write_duplicates_artifact(self.layout.corpus_dir, self.ctx.duplicate_records)

        book_stages = stages_enabled_by_config(self.config, scope="book")
        corpus_stages = (
            []
            if skip_corpus
            else stages_enabled_by_config(self.config, scope="corpus")
        )

        write_json(self.layout.run_manifest, self._initial_manifest(selected, book_stages, corpus_stages))

        total_books = len(selected)
        for i, job in enumerate(selected, start=1):
            if i == 1 or i % self.config.logging.progress_every == 0 or i == total_books:
                log_progress(logger, i, total_books, label="books", extra={"book_id": job.book_id})
            try:
                self._run_book(job, book_stages)
            except Exception as exc:  # noqa: BLE001 — isolate per book
                rec = failure_record(job.book_id, "pipeline", exc, continued=True)
                self.ctx.failures.append(rec)
                append_jsonl(self.layout.logs_dir / "failures.jsonl", rec)
                logger.exception("Book failed in isolation: %s", job.book_id)
            finally:
                release_cuda_memory()

        if self.ctx.duplicate_records:
            write_duplicates_artifact(self.layout.corpus_dir, self.ctx.duplicate_records)

        if corpus_stages and selected:
            logger.info("Running %d corpus stages", len(corpus_stages))
            try:
                self._run_corpus(selected, corpus_stages)
            except Exception as exc:  # noqa: BLE001
                rec = failure_record("*", "corpus", exc, continued=True)
                self.ctx.failures.append(rec)
                append_jsonl(self.layout.logs_dir / "failures.jsonl", rec)
                logger.exception("Corpus stage failed")

        summary = self._build_summary(selected)
        summary["duplicates"] = {
            "n_duplicates": len(self.ctx.duplicate_records),
            "duplicates": list(self.ctx.duplicate_records),
        }
        write_json(self.layout.run_summary, summary)
        write_json(self.layout.run_manifest, self._final_manifest(selected, book_stages, corpus_stages, summary))
        logger.info(
            "Run complete: %d books, %d stage results, %d failures, %d duplicates",
            len(selected),
            len(self.ctx.results),
            len(self.ctx.failures),
            len(self.ctx.duplicate_records),
        )
        self._write_validation_summary_best_effort()
        return summary

    def _write_validation_summary_best_effort(self) -> None:
        """Inspect just-written outputs and refresh ``validation_summary.json``.

        Best-effort: validation itself never recomputes analyses and must
        never fail a run that otherwise completed. Any error here is logged
        and swallowed.
        """
        try:
            from book_analyzer.validation.summary import write_validation_summary

            write_validation_summary(self.layout)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Post-run validation summary failed (non-fatal): %s", exc)

    # -------------------------------------------------------------- internals --

    def _filter_books(
        self,
        books: Sequence[BookJob],
        book_filter: str | Sequence[str] | None,
    ) -> list[BookJob]:
        """Backward-compatible wrapper around :func:`filter_book_jobs`."""
        return filter_book_jobs(books, book_filter)

    def _run_book(self, job: BookJob, stages: Sequence[StageSpec]) -> None:
        ensure_book_layout(self.layout, job.book_id)
        from book_analyzer.persistence.cache import detect_incomplete_run

        leftover = detect_incomplete_run(self.layout, job.book_id)
        if leftover:
            logger.warning(
                "Incomplete artifacts for %s (%d leftover .tmp file(s)); "
                "resume/force will rebuild affected stages. examples=%s",
                job.book_id,
                len(leftover),
                leftover[:5],
            )
        completed: dict[str, str] = {}
        scheduled = {s.key for s in stages}
        for idx, spec in enumerate(stages):
            blocker = self._dependency_blocker(spec, completed, scheduled=scheduled)
            if blocker:
                result = StageResult(
                    stage=spec.key,
                    book_id=job.book_id,
                    status="skipped",
                    message=blocker,
                )
                self.ctx.results.append(result)
                completed[spec.key] = result.status
                logger.info("Skip %s / %s: %s", job.book_id, spec.key, blocker)
                continue
            result = self._execute_stage(spec, job)
            self.ctx.results.append(result)
            completed[spec.key] = result.status
            if result.status == "failed":
                # Continue remaining stages; isolation is per-stage as well.
                self.ctx.failures.append(
                    result.error
                    or failure_record(job.book_id, spec.key, RuntimeError(result.message))
                )
            # After extract, skip remaining analysis when content is a known duplicate.
            dup_of = (result.artifacts or {}).get("duplicate_of") or (job.meta or {}).get("duplicate_of")
            if (
                dup_of
                and spec.key == StageName.EXTRACT.value
                and self.config.discovery.skip_duplicate_content
            ):
                for later in stages[idx + 1 :]:
                    skip = StageResult(
                        stage=later.key,
                        book_id=job.book_id,
                        status="skipped",
                        message=f"likely duplicate of {dup_of}; analysis skipped",
                    )
                    self.ctx.results.append(skip)
                    completed[later.key] = skip.status
                logger.warning(
                    "Skipping remaining stages for %s (likely duplicate of %s)",
                    job.book_id,
                    dup_of,
                )
                break

    def _run_corpus(self, books: Sequence[BookJob], stages: Sequence[StageSpec]) -> None:
        # Corpus source hash covers all selected book source hashes.
        corpus_hash = hash_inputs([b.source_path for b in books]) if books else "empty"
        corpus_job = BookJob(book_id="*", source_path=self.layout.root, source_hash=corpus_hash)
        completed: dict[str, str] = {}
        scheduled = {s.key for s in stages}
        for spec in stages:
            blocker = self._dependency_blocker(spec, completed, scheduled=scheduled)
            if blocker:
                result = StageResult(
                    stage=spec.key,
                    book_id=None,
                    status="skipped",
                    message=blocker,
                )
                self.ctx.results.append(result)
                completed[spec.key] = result.status
                logger.info("Skip corpus / %s: %s", spec.key, blocker)
                continue
            result = self._execute_stage(spec, corpus_job, corpus_books=books)
            self.ctx.results.append(result)
            completed[spec.key] = result.status
            if result.status == "failed":
                self.ctx.failures.append(
                    result.error
                    or failure_record("*", spec.key, RuntimeError(result.message))
                )

    @staticmethod
    def _dependency_blocker(
        spec: StageSpec,
        completed: Mapping[str, str],
        *,
        scheduled: set[str] | None = None,
    ) -> str | None:
        """Return a skip message when a required dependency failed or was skipped.

        Dependencies that are not part of the current scheduled stage list
        (e.g. disabled via ``analyses.*``) are ignored so optional analysis
        families do not cascade-block unrelated dependents.

        Upstream stages marked ``optional=True`` never cascade-block: their
        failure or skip is recorded but dependents still run.
        """
        for dep in spec.depends_on:
            if scheduled is not None and dep.value not in scheduled:
                continue
            try:
                if get_stage(dep).optional:
                    continue
            except KeyError:
                pass
            status = completed.get(dep.value)
            if status is None:
                return (
                    f"dependency '{dep.value}' did not complete "
                    "(not yet run in this pass)"
                )
            if status not in _OK_DEP_STATUSES:
                return f"dependency '{dep.value}' status={status}"
        return None

    def _upstream_cache_extra(self, spec: StageSpec, book_id: str | None) -> dict[str, Any]:
        """Fold upstream stage marker digests / artifact hashes into the cache key."""
        if not spec.depends_on:
            return {}
        upstream: dict[str, Any] = {}
        for dep in spec.depends_on:
            marker = self.ctx.cache.load_marker(dep.value, book_id)
            if marker is None:
                upstream[dep.value] = None
            else:
                upstream[dep.value] = {
                    "cache_key": marker.cache_key,
                    "artifacts": dict(marker.artifacts),
                }
        return {"upstream": upstream}

    def _execute_stage(
        self,
        spec: StageSpec,
        job: BookJob,
        *,
        corpus_books: Sequence[BookJob] | None = None,
    ) -> StageResult:
        book_id = None if spec.scope == "corpus" else job.book_id
        models = {
            k: v
            for k, v in self.config.model_names().items()
            if k in spec.model_keys or not spec.model_keys
        }
        # Only fold listed model keys when the cache flag allows it.
        model_payload: dict[str, str] | None = None
        if self.config.cache.invalidate_on_model_change and spec.model_keys:
            model_payload = {
                k: self.config.model_names()[k]
                for k in spec.model_keys
                if k in self.config.model_names()
            }
        key = build_cache_key(
            stage=spec.key,
            book_id=book_id,
            source_hash=job.source_hash,
            config=self._stage_config_slice(spec),
            models=model_payload,
            extra=self._upstream_cache_extra(spec, book_id),
        )

        required = self._resolve_artifacts(spec, book_id)
        check_cache = self.resume and not self.force and self.config.cache.enabled
        marker_status: str | None = None
        if check_cache:
            marker = self.ctx.cache.load_marker(spec.key, book_id)
            marker_status = marker.meta.get("status") if marker else None
        # A prior partial/unavailable completion may legitimately be missing
        # some of the stage's declared artifact_globs (e.g. a language-gated
        # analysis only wrote a meta.json); relax the existence check so such
        # stages resume from cache instead of recomputing every run.
        relaxed = marker_status in _RELAXED_CACHE_STATUSES
        check_required = None if relaxed else required
        if check_cache and self.ctx.cache.is_complete(key, required_artifacts=check_required):
            logger.info("Cached skip %s / %s", book_id or "corpus", spec.key)
            return StageResult(
                stage=spec.key,
                book_id=book_id,
                status="cached",
                message=f"cache hit ({marker_status})" if relaxed else "cache hit",
                artifacts={str(i): str(p) for i, p in enumerate(required)},
            )

        handler = self.ctx.handlers.get(spec.key)
        if handler is None:
            return StageResult(
                stage=spec.key,
                book_id=book_id,
                status="skipped",
                message="no handler registered",
            )

        t0 = time.perf_counter()
        try:
            kwargs: dict[str, Any] = {
                "job": job,
                "config": self.config,
                "layout": self.layout,
                "device": self.device,
                "ctx": self.ctx,
            }
            if corpus_books is not None:
                kwargs["books"] = corpus_books
            result = handler(**kwargs)
            if not isinstance(result, StageResult):
                result = StageResult(
                    stage=spec.key,
                    book_id=book_id,
                    status="success",
                    message=str(result),
                )
            result.stage = spec.key
            result.book_id = book_id
            result.duration_sec = time.perf_counter() - t0
            if (
                result.status in {"success", "cached", "partial", "unavailable"}
                and self.config.cache.enabled
            ):
                arts_raw = {k: Path(v) for k, v in result.artifacts.items()} or {
                    f"a{i}": p for i, p in enumerate(required)
                }
                # Defensive: only cache artifacts that are real, existing files.
                # Handlers occasionally stash non-path values in ``artifacts``
                # (e.g. a duplicate book_id); StageCache.mark_complete requires
                # every declared artifact to exist, so silently drop anything
                # that isn't an actual file rather than raising.
                arts = {k: p for k, p in arts_raw.items() if isinstance(p, Path) and p.is_file()}
                if result.status in {"success", "cached"}:
                    missing_required = [p for p in required if not p.exists()]
                    if missing_required:
                        logger.warning(
                            "Stage %s reported %s but required artifacts missing; "
                            "not marking cache complete: %s",
                            spec.key,
                            result.status,
                            [str(p) for p in missing_required[:5]],
                        )
                    else:
                        self.ctx.cache.mark_complete(
                            key, artifacts=arts, meta={"models": models, "status": result.status}
                        )
                else:
                    # partial/unavailable: cache whatever artifacts the handler
                    # actually produced (often just a meta.json explaining the
                    # degradation) so gated/incomplete stages don't recompute
                    # on every resumed run; artifact_globs need not all exist.
                    self.ctx.cache.mark_complete(
                        key, artifacts=arts, meta={"models": models, "status": result.status}
                    )
            return result
        except Exception as exc:  # noqa: BLE001
            duration = time.perf_counter() - t0
            err = failure_record(
                book_id or "*",
                spec.key,
                exc,
                continued=True,
                remediation="Inspect logs; re-run with --force for this book after fixing.",
            )
            err["traceback"] = traceback.format_exc(limit=20)
            append_jsonl(self.layout.logs_dir / "failures.jsonl", err)
            logger.error("Stage %s failed for %s: %s", spec.key, book_id, exc)
            return StageResult(
                stage=spec.key,
                book_id=book_id,
                status="failed",
                message=str(exc),
                duration_sec=duration,
                error=err,
            )

    def _stage_config_slice(self, spec: StageSpec) -> dict[str, Any]:
        """Subset of config that should invalidate this stage's cache.

        Gated by ``CacheConfig.invalidate_on_config_change``. When enabled,
        declared ``config_sections`` (plus analyses/schema) are hashed; when
        disabled, only stage identity and schema version are included.
        """
        full = self.config.model_dump(mode="json")
        if not self.config.cache.invalidate_on_config_change:
            return {
                "schema_version": full.get("schema_version"),
                "stage": spec.key,
            }
        if not spec.config_sections:
            # Always include analyses flag + schema for the stage.
            return {
                "schema_version": full.get("schema_version"),
                "analyses": {spec.analysis_flag: True} if spec.analysis_flag else {},
                "stage": spec.key,
            }
        sliced: dict[str, Any] = {
            "schema_version": full.get("schema_version"),
            "stage": spec.key,
        }
        for section in spec.config_sections:
            if section in full:
                sliced[section] = full[section]
        if spec.analysis_flag:
            sliced["analyses"] = {spec.analysis_flag: getattr(self.config.analyses, spec.analysis_flag)}
        return sliced

    def _resolve_artifacts(self, spec: StageSpec, book_id: str | None) -> list[Path]:
        paths: list[Path] = []
        for rel in spec.artifact_globs:
            if spec.scope == "book" and book_id:
                paths.append(self.layout.book_dir(book_id) / rel)
            else:
                paths.append(self.layout.root / rel)
        return paths

    def _initial_manifest(
        self,
        books: Sequence[BookJob],
        book_stages: Sequence[StageSpec],
        corpus_stages: Sequence[StageSpec],
    ) -> dict[str, Any]:
        return {
            "run_id": self.ctx.run_id,
            "status": "running",
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.ctx.started_at)),
            "application_version": __version__,
            "schema_version": __schema_version__,
            "python_version": sys.version,
            "platform": platform.platform(),
            "device": self.device.to_dict(),
            "config": self.config.model_dump(mode="json"),
            "models": self.config.model_names(),
            "seeds": self.config.seeds.model_dump(),
            "resume": self.resume,
            "force": self.force,
            "books": [
                {
                    "book_id": b.book_id,
                    "source_path": str(b.source_path),
                    "source_hash": b.source_hash,
                }
                for b in books
            ],
            "book_stages": [s.key for s in book_stages],
            "corpus_stages": [s.key for s in corpus_stages],
            "git_commit": _git_commit(),
        }

    def _final_manifest(
        self,
        books: Sequence[BookJob],
        book_stages: Sequence[StageSpec],
        corpus_stages: Sequence[StageSpec],
        summary: dict[str, Any],
    ) -> dict[str, Any]:
        manifest = self._initial_manifest(books, book_stages, corpus_stages)
        manifest.update(
            {
                "status": "completed" if not self.ctx.failures else "completed_with_failures",
                "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "duration_sec": time.time() - self.ctx.started_at,
                "summary": summary,
                "failures": self.ctx.failures,
            }
        )
        return manifest

    def _build_summary(self, books: Sequence[BookJob]) -> dict[str, Any]:
        by_status: dict[str, int] = {}
        for r in self.ctx.results:
            by_status[r.status] = by_status.get(r.status, 0) + 1
        return {
            "run_id": self.ctx.run_id,
            "n_books": len(books),
            "n_stage_results": len(self.ctx.results),
            "status_counts": by_status,
            "n_failures": len(self.ctx.failures),
            "duration_sec": time.time() - self.ctx.started_at,
            "device": self.device.device,
            "output_dir": str(self.layout.root),
            "results": [r.to_dict() for r in self.ctx.results],
        }


def make_book_job(source_path: Path | str, book_id: str | None = None) -> BookJob:
    """Helper to build a :class:`BookJob` with content hash."""
    from book_analyzer.models.identifiers import make_book_id

    path = Path(source_path)
    digest = file_hash(path) if path.is_file() else "missing"
    bid = book_id or make_book_id(path, source_hash=digest)
    return BookJob(book_id=bid, source_path=path, source_hash=digest)


def run_corpus(
    *,
    epubs: Sequence[Path] | None = None,
    input_dir: Path | str | None = None,
    output_dir: Path | str = "outputs",
    resume: bool = False,
    force: bool = False,
    book_filters: Sequence[str] | None = None,
    config_path: Path | str | None = None,
    config: AppConfig | None = None,
    skip_corpus: bool = False,
) -> dict[str, Any]:
    """CLI-facing entry: discover books, register handlers, run the pipeline."""
    from book_analyzer.epub.discovery import discover_epubs
    from book_analyzer.pipeline.handlers import build_default_handlers

    overrides: dict[str, Any] = {"output": {"dir": str(output_dir)}}
    if input_dir is not None:
        overrides["discovery"] = {"input_dir": str(input_dir)}
    cfg = config or load_config(config_path, overrides=overrides)
    if config is not None and output_dir:
        # Honor explicit output even when a prebuilt config is supplied.
        cfg = cfg.model_copy(update={"output": cfg.output.model_copy(update={"dir": Path(output_dir)})})

    setup_logging(cfg.logging.level, json_logs=cfg.logging.json_logs)
    apply_global_seed(cfg.seeds.global_seed)

    paths: list[Path]
    if epubs is not None:
        paths = [Path(p) for p in epubs]
    elif input_dir is not None:
        paths = discover_epubs(input_dir, recursive=cfg.discovery.recursive)
    else:
        paths = discover_epubs(cfg.discovery.input_dir, recursive=cfg.discovery.recursive)

    runner = PipelineRunner(
        config=cfg,
        resume=(resume or cfg.cache.resume_by_default) and not force,
        force=force,
    )
    runner.register_handlers(build_default_handlers())
    jobs = [make_book_job(p) for p in paths]
    summary = runner.run(jobs, book_filter=book_filters, skip_corpus=skip_corpus)
    summary.setdefault("n_failed", summary.get("n_failures", 0))
    return summary


# Alias used by some CLI discovery paths
analyze_corpus = run_corpus


def _git_commit() -> str | None:
    try:
        import subprocess

        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            cwd=Path(__file__).resolve().parents[2],
            text=True,
        )
        return out.strip() or None
    except Exception:  # noqa: BLE001
        return None


# Re-export stage lists for callers
__all__ = [
    "BookFilterError",
    "BookJob",
    "PipelineRunner",
    "RunContext",
    "apply_global_seed",
    "filter_book_jobs",
    "make_book_job",
    "run_corpus",
    "analyze_corpus",
    "BOOK_STAGES",
    "CORPUS_STAGES",
]
