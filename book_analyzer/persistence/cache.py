"""Stage-level caching, input hashing, and resume detection.

A completed stage is recorded as a small JSON marker under
``outputs/.cache/`` containing the cache key and artifact checksums. Stages
are skipped on ``--resume`` when the key still matches.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from book_analyzer.models.identifiers import content_hash, file_hash
from book_analyzer.persistence import io as pio
from book_analyzer.persistence.paths import OutputLayout

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "1.0.0"


@dataclass
class CacheKey:
    """Deterministic key invalidating a stage when inputs/config/models change."""

    stage: str
    book_id: str | None
    source_hash: str
    config_hash: str
    model_hash: str
    schema_version: str = SCHEMA_VERSION
    extra: dict[str, Any] = field(default_factory=dict)

    def digest(self) -> str:
        payload = {
            "stage": self.stage,
            "book_id": self.book_id,
            "source_hash": self.source_hash,
            "config_hash": self.config_hash,
            "model_hash": self.model_hash,
            "schema_version": self.schema_version,
            "extra": self.extra,
        }
        blob = json.dumps(payload, sort_keys=True, default=str)
        return content_hash(blob)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["digest"] = self.digest()
        return d


@dataclass
class StageMarker:
    """On-disk record of a successfully completed stage."""

    stage: str
    book_id: str | None
    cache_key: str
    finished_at: str
    artifacts: dict[str, str] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StageMarker:
        return cls(
            stage=str(data["stage"]),
            book_id=data.get("book_id"),
            cache_key=str(data["cache_key"]),
            finished_at=str(data["finished_at"]),
            artifacts=dict(data.get("artifacts") or {}),
            meta=dict(data.get("meta") or {}),
        )


def hash_config(config: Mapping[str, Any] | Any) -> str:
    """Hash a configuration object for cache invalidation."""
    if hasattr(config, "model_dump"):
        data = config.model_dump()
    elif isinstance(config, Mapping):
        data = dict(config)
    else:
        data = {"repr": repr(config)}
    return content_hash(json.dumps(data, sort_keys=True, default=str))


def hash_models(model_names: Mapping[str, str] | Sequence[str] | None) -> str:
    """Hash selected model names/revisions."""
    if model_names is None:
        return content_hash("")
    if isinstance(model_names, Mapping):
        payload = dict(model_names)
    else:
        payload = {"models": list(model_names)}
    return content_hash(json.dumps(payload, sort_keys=True, default=str))


def hash_inputs(paths: Iterable[Path | str]) -> str:
    """Combined content hash of one or more input files."""
    digests: list[str] = []
    for p in paths:
        path = Path(p)
        if path.is_file():
            digests.append(f"{path.name}:{file_hash(path)}")
        elif path.is_dir():
            for child in sorted(path.rglob("*")):
                if child.is_file():
                    digests.append(f"{child.relative_to(path).as_posix()}:{file_hash(child)}")
        else:
            digests.append(f"missing:{path.as_posix()}")
    return content_hash("\n".join(digests))


def hash_bytes(data: bytes) -> str:
    """SHA-256 hex digest of raw bytes (companion to :func:`hash_inputs`)."""
    return hashlib.sha256(data).hexdigest()


def build_cache_key(
    *,
    stage: str,
    book_id: str | None,
    source_hash: str,
    config: Mapping[str, Any] | Any,
    models: Mapping[str, str] | Sequence[str] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> CacheKey:
    return CacheKey(
        stage=stage,
        book_id=book_id,
        source_hash=source_hash,
        config_hash=hash_config(config),
        model_hash=hash_models(models),
        extra=dict(extra or {}),
    )


class StageCache:
    """Read/write stage completion markers for resume support."""

    def __init__(self, layout: OutputLayout) -> None:
        self.layout = layout

    def marker_path(self, stage: str, book_id: str | None = None) -> Path:
        if book_id:
            return self.layout.stage_marker(book_id, stage)
        return self.layout.corpus_stage_marker(stage)

    def load_marker(self, stage: str, book_id: str | None = None) -> StageMarker | None:
        path = self.marker_path(stage, book_id)
        try:
            data = pio.read_json(path, default=None)
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            logger.warning("Corrupt stage marker %s: %s", path, exc)
            return None
        if not data:
            return None
        try:
            return StageMarker.from_dict(data)
        except (KeyError, TypeError, ValueError) as exc:
            logger.warning("Corrupt stage marker %s: %s", path, exc)
            return None

    def is_complete(
        self,
        key: CacheKey,
        *,
        required_artifacts: Sequence[Path | str] | None = None,
    ) -> bool:
        """Return True if the stage marker matches *key* and artifacts exist.

        When the marker recorded artifact content hashes and *required_artifacts*
        has the same cardinality, those hashes are re-checked so a nonempty but
        rewritten/corrupt file does not produce a false cache hit. Markers that
        recorded any artifact as ``\"missing\"`` are never treated as complete.
        """
        marker = self.load_marker(key.stage, key.book_id)
        if marker is None:
            return False
        if marker.cache_key != key.digest():
            logger.debug(
                "Cache miss for %s/%s: key mismatch",
                key.book_id or "corpus",
                key.stage,
            )
            return False
        if any(h == "missing" for h in marker.artifacts.values()):
            logger.debug(
                "Cache miss for %s/%s: marker recorded missing artifacts",
                key.book_id or "corpus",
                key.stage,
            )
            return False

        required = [Path(p) for p in (required_artifacts or ())]
        for art in required:
            if not pio.file_exists_nonempty(art):
                logger.debug(
                    "Cache miss for %s/%s: missing artifact %s",
                    key.book_id or "corpus",
                    key.stage,
                    art,
                )
                return False

        # When we have a 1:1 recorded hash set, verify content still matches.
        recorded = list(marker.artifacts.values())
        if required and recorded and len(required) == len(recorded):
            try:
                actual = sorted(file_hash(p) for p in required)
            except OSError as exc:
                logger.debug(
                    "Cache miss for %s/%s: could not hash artifacts: %s",
                    key.book_id or "corpus",
                    key.stage,
                    exc,
                )
                return False
            expected = sorted(recorded)
            if actual != expected:
                logger.debug(
                    "Cache miss for %s/%s: artifact content hash mismatch",
                    key.book_id or "corpus",
                    key.stage,
                )
                return False
        return True

    def mark_complete(
        self,
        key: CacheKey,
        *,
        artifacts: Mapping[str, Path | str] | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> Path:
        """Write a stage completion marker atomically.

        Raises ``PersistenceError`` if any declared artifact path is missing so
        a success marker cannot claim incomplete outputs.
        """
        artifact_hashes: dict[str, str] = {}
        missing: list[str] = []
        for name, path in (artifacts or {}).items():
            p = Path(path)
            if p.is_file() and p.stat().st_size > 0:
                artifact_hashes[name] = file_hash(p)
            else:
                missing.append(f"{name}={p}")
        if missing:
            raise pio.PersistenceError(
                f"Cannot mark stage {key.stage!r} complete; missing artifacts: "
                + ", ".join(missing)
            )
        marker = StageMarker(
            stage=key.stage,
            book_id=key.book_id,
            cache_key=key.digest(),
            finished_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            artifacts=artifact_hashes,
            meta={
                **(meta or {}),
                "key_components": {
                    "source_hash": key.source_hash,
                    "config_hash": key.config_hash,
                    "model_hash": key.model_hash,
                    "schema_version": key.schema_version,
                },
            },
        )
        path = self.marker_path(key.stage, key.book_id)
        pio.write_json(path, marker.to_dict())
        return path

    def invalidate(self, stage: str, book_id: str | None = None) -> bool:
        """Remove a stage marker; return True if one existed."""
        path = self.marker_path(stage, book_id)
        if not path.exists():
            return False
        try:
            path.unlink()
        except FileNotFoundError:
            return False
        return True

    def invalidate_book(self, book_id: str) -> int:
        """Remove all stage markers for a book. Returns count removed."""
        cache_dir = self.layout.book_cache_dir(book_id)
        if not cache_dir.exists():
            return 0
        count = 0
        for path in list(cache_dir.glob("*.done.json")):
            if not path.exists():
                continue
            try:
                path.unlink()
                count += 1
            except FileNotFoundError:
                continue
            except OSError as exc:
                logger.warning("Failed to remove cache marker %s: %s", path, exc)
        return count

    def list_completed(self, book_id: str | None = None) -> list[StageMarker]:
        """List completed stage markers for a book or the corpus cache."""
        if book_id:
            directory = self.layout.book_cache_dir(book_id)
        else:
            directory = self.layout.cache_dir / "corpus"
        if not directory.exists():
            return []
        out: list[StageMarker] = []
        for path in sorted(directory.glob("*.done.json")):
            try:
                data = pio.read_json(path, default=None)
            except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                continue
            if data:
                try:
                    out.append(StageMarker.from_dict(data))
                except (KeyError, TypeError, ValueError):
                    continue
        return out


def detect_incomplete_run(layout: OutputLayout, book_id: str) -> list[str]:
    """Heuristically list stages whose temp files remain (interrupted writes)."""
    incomplete: list[str] = []
    book_root = layout.book_dir(book_id)
    cache_root = layout.book_cache_dir(book_id)
    roots = [p for p in (book_root, cache_root) if p.exists()]
    seen: set[str] = set()
    for root in roots:
        for tmp in root.rglob("*.tmp"):
            try:
                rel = str(tmp.relative_to(layout.root))
            except ValueError:
                rel = str(tmp)
            if rel not in seen:
                seen.add(rel)
                incomplete.append(rel)
    return incomplete
