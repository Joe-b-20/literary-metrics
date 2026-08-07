"""Lightweight duplicate-edition detection for discovery / analyze.

Groups EPUBs by source file hash (identical bytes) and, when available,
extracted body content hashes. Records are always written for reporting
(corpus UI, run summary). Whether analysis is skipped is controlled by
``discovery.skip_duplicate_content`` (default False) so intentional
alternate editions/formats can still be fully analyzed for near-match tests.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class DuplicateRecord:
    book_id: str
    source_path: str
    duplicate_of: str
    reason: str
    source_hash: str | None = None
    content_hash: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "book_id": self.book_id,
            "source_path": self.source_path,
            "duplicate_of": self.duplicate_of,
            "reason": self.reason,
            "source_hash": self.source_hash,
            "content_hash": self.content_hash,
        }


@dataclass
class DedupeResult:
    kept: list[Any]
    duplicates: list[DuplicateRecord] = field(default_factory=list)

    def to_summary(self) -> dict[str, Any]:
        return {
            "n_kept": len(self.kept),
            "n_duplicates": len(self.duplicates),
            "duplicates": [d.to_dict() for d in self.duplicates],
        }


def _normalize_digest(value: Any) -> str:
    """Return a stripped digest string, or ``""`` when missing/blank."""
    if value is None:
        return ""
    text = str(value).strip()
    return text


def dedupe_book_jobs(
    jobs: Sequence[Any],
    *,
    skip_duplicates: bool = True,
) -> DedupeResult:
    """Deduplicate :class:`~book_analyzer.pipeline.runner.BookJob`-like objects by ``source_hash``.

    The first job for each hash is kept. Later jobs are recorded as duplicates
    of the first. When *skip_duplicates* is False, all jobs are kept but
    duplicate records are still returned for reporting.

    Jobs with a missing/blank ``source_hash`` are never treated as duplicates of
    each other — without a digest there is no evidence they are identical.
    """
    seen: dict[str, str] = {}
    kept: list[Any] = []
    duplicates: list[DuplicateRecord] = []

    for job in jobs:
        digest = _normalize_digest(getattr(job, "source_hash", None))
        book_id = str(getattr(job, "book_id", None) or "unknown")
        source_path = str(getattr(job, "source_path", "") or "")
        if not digest:
            kept.append(job)
            continue
        if digest in seen:
            primary = seen[digest]
            rec = DuplicateRecord(
                book_id=book_id,
                source_path=source_path,
                duplicate_of=primary,
                reason="identical_source_hash",
                source_hash=digest,
            )
            duplicates.append(rec)
            logger.warning(
                "Likely duplicate edition: %s is identical to %s (source_hash=%s)",
                book_id,
                primary,
                digest[:12],
            )
            meta = getattr(job, "meta", None)
            if isinstance(meta, dict):
                meta["duplicate_of"] = primary
                meta["duplicate_reason"] = "identical_source_hash"
            if not skip_duplicates:
                kept.append(job)
            continue
        seen[digest] = book_id
        kept.append(job)

    if duplicates:
        logger.info(
            "Dedup: kept %d book(s), flagged %d duplicate(s)",
            len(kept),
            len(duplicates),
        )
    return DedupeResult(kept=kept, duplicates=duplicates)


def register_content_hash(
    registry: dict[str, str],
    *,
    book_id: str,
    content_hash: str | None,
) -> str | None:
    """Register an extracted body hash; return the primary book_id if duplicate."""
    digest = _normalize_digest(content_hash)
    if not digest:
        return None
    if digest in registry:
        return registry[digest]
    registry[digest] = book_id
    return None


def write_duplicates_artifact(corpus_dir: Path | str, duplicates: Iterable[DuplicateRecord | dict]) -> Path:
    """Persist duplicate records under ``corpus/duplicates.json``."""
    from book_analyzer.persistence.io import write_json

    path = Path(corpus_dir) / "duplicates.json"
    rows = [d.to_dict() if isinstance(d, DuplicateRecord) else dict(d) for d in duplicates]
    write_json(path, {"n_duplicates": len(rows), "duplicates": rows})
    return path
