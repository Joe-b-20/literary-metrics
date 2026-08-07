"""Stable identifier generation and content hashing for text units.

Identifiers are deterministic where practical so analytical outputs can be
joined across runs when the source EPUB and structural decisions match.
"""

from __future__ import annotations

import hashlib
import re
import time
import uuid
from pathlib import Path

# Filesystem-safe slug: alphanumerics plus ``.``, ``_``, and ``-``.
_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MULTI_SEP_RE = re.compile(r"[-_.]{2,}")


def _require_nonnegative(name: str, value: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    return value


def content_hash(text: str, *, algorithm: str = "sha256") -> str:
    """Return a hex digest of *text* encoded as UTF-8.

    Parameters
    ----------
    text:
        Arbitrary Unicode text to hash.
    algorithm:
        Hashlib algorithm name. Defaults to ``sha256``.
    """
    h = hashlib.new(algorithm)
    h.update(text.encode("utf-8"))
    return h.hexdigest()


def file_hash(path: Path | str, *, algorithm: str = "sha256", chunk_size: int = 1024 * 1024) -> str:
    """Return a hex digest of the file at *path*.

    ``chunk_size`` must be >= 1. A zero size would make ``read(0)`` return empty
    bytes immediately and incorrectly hash as empty content.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    path = Path(path)
    h = hashlib.new(algorithm)
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def short_hash(text: str, *, length: int = 12) -> str:
    """Return a truncated SHA-256 hex digest for compact identifiers.

    ``length`` must be >= 1. Negative lengths are rejected because Python
    slicing would otherwise return a suffix of the digest rather than a prefix.
    """
    if length < 1:
        raise ValueError(f"length must be >= 1, got {length}")
    return content_hash(text)[:length]


def filesystem_safe_slug(value: str, *, max_length: int = 64, fallback: str = "book") -> str:
    """Create a filesystem-safe slug from a title or filename stem.

    Allowed characters are ``A-Za-z0-9._-``. Does not attempt to be unique;
    callers should append a hash suffix.
    """
    if max_length < 1:
        raise ValueError(f"max_length must be >= 1, got {max_length}")
    if not fallback:
        raise ValueError("fallback must be a non-empty string")

    cleaned = value.strip().replace(" ", "_")
    cleaned = _SLUG_RE.sub("_", cleaned)
    cleaned = _MULTI_SEP_RE.sub("_", cleaned).strip("._-")
    if not cleaned:
        cleaned = fallback
    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length].rstrip("._-")
    return cleaned or fallback


def make_run_id(*, prefix: str = "run") -> str:
    """Generate a unique run identifier including a timestamp and UUID fragment."""
    if not prefix:
        raise ValueError("prefix must be a non-empty string")
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return f"{prefix}_{stamp}_{uuid.uuid4().hex[:8]}"


def make_book_id(
    source_path: Path | str,
    *,
    source_hash: str | None = None,
    title: str | None = None,
) -> str:
    """Generate a stable book identifier from path (and optional content hash).

    Format: ``{slug}_{hash12}`` where the hash covers the absolute path, optional
    content hash, and the slug stem (title or path stem), ensuring uniqueness
    even when titles collide.
    """
    path = Path(source_path)
    stem = title or path.stem
    slug = filesystem_safe_slug(stem)
    material = f"{path.resolve()}|{source_hash or ''}|{stem}"
    return f"{slug}_{short_hash(material)}"


def make_section_id(book_id: str, section_index: int) -> str:
    """Stable section id: ``{book_id}__sec_{index:04d}``."""
    _require_nonnegative("section_index", section_index)
    return f"{book_id}__sec_{section_index:04d}"


def make_chapter_id(book_id: str, chapter_index: int) -> str:
    """Stable chapter id: ``{book_id}__ch_{index:04d}``.

    Only assigned when a structural decision confidently identifies a chapter.
    """
    _require_nonnegative("chapter_index", chapter_index)
    return f"{book_id}__ch_{chapter_index:04d}"


def make_paragraph_id(book_id: str, section_id: str, paragraph_index: int) -> str:
    """Stable paragraph id scoped to book and section.

    Preferentially strips a ``{book_id}__`` prefix from *section_id* so the
    paragraph id stays ``{book_id}__sec_NNNN__p_MMMMM`` for normal section ids.
    """
    _require_nonnegative("paragraph_index", paragraph_index)
    prefix = f"{book_id}__"
    if section_id.startswith(prefix):
        sec_key = section_id[len(prefix) :]
    elif "__" in section_id:
        sec_key = section_id.rsplit("__", 1)[-1]
    else:
        sec_key = section_id
    if not sec_key:
        raise ValueError(f"section_id {section_id!r} produced an empty section key")
    return f"{book_id}__{sec_key}__p_{paragraph_index:05d}"


def make_sentence_id(paragraph_id: str, sentence_index: int) -> str:
    """Stable sentence id scoped to its parent paragraph."""
    _require_nonnegative("sentence_index", sentence_index)
    return f"{paragraph_id}__s_{sentence_index:03d}"


def make_excluded_id(book_id: str, index: int) -> str:
    """Stable identifier for an excluded / classified segment record."""
    _require_nonnegative("index", index)
    return f"{book_id}__excl_{index:05d}"
