"""Output directory layout for Book Analyzer artifacts.

All path helpers are pure functions over an ``outputs/`` root so callers can
redirect storage via configuration without scattering path literals.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

# Filesystem path components must be single segments — no separators, no
# traversal, no absolute paths (``Path(base) / "/etc"`` would discard *base*).
_SAFE_COMPONENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def safe_path_component(value: str, *, kind: str = "path component") -> str:
    """Validate a single path segment used under the outputs tree.

    Raises ``ValueError`` when *value* could escape its parent directory via
    ``..``, separators, or an absolute path.
    """
    if not value or value in {".", ".."}:
        raise ValueError(f"Invalid {kind}: {value!r}")
    if "/" in value or "\\" in value or "\x00" in value:
        raise ValueError(f"Invalid {kind} (contains separator): {value!r}")
    if Path(value).is_absolute():
        raise ValueError(f"Invalid {kind} (absolute path): {value!r}")
    if not _SAFE_COMPONENT_RE.fullmatch(value):
        raise ValueError(f"Invalid {kind} (unsafe characters): {value!r}")
    return value


@dataclass(frozen=True)
class OutputLayout:
    """Resolved paths for a single analysis run."""

    root: Path

    @property
    def run_manifest(self) -> Path:
        return self.root / "run_manifest.json"

    @property
    def run_summary(self) -> Path:
        return self.root / "run_summary.json"

    @property
    def catalog_db(self) -> Path:
        return self.root / "catalog.duckdb"

    @property
    def cache_dir(self) -> Path:
        return self.root / ".cache"

    @property
    def corpus_dir(self) -> Path:
        return self.root / "corpus"

    @property
    def books_dir(self) -> Path:
        return self.root / "books"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    def book_dir(self, book_id: str) -> Path:
        return self.books_dir / safe_path_component(book_id, kind="book_id")

    def book_metadata_dir(self, book_id: str) -> Path:
        return self.book_dir(book_id) / "metadata"

    def book_source_dir(self, book_id: str) -> Path:
        return self.book_dir(book_id) / "source"

    def book_text_dir(self, book_id: str) -> Path:
        return self.book_dir(book_id) / "text"

    def book_analysis_dir(self, book_id: str) -> Path:
        return self.book_dir(book_id) / "analysis"

    def book_embeddings_dir(self, book_id: str) -> Path:
        return self.book_dir(book_id) / "embeddings"

    def book_quality_dir(self, book_id: str) -> Path:
        return self.book_dir(book_id) / "quality"

    def book_report_dir(self, book_id: str) -> Path:
        return self.book_dir(book_id) / "report"

    def book_cache_dir(self, book_id: str) -> Path:
        return self.cache_dir / "books" / safe_path_component(book_id, kind="book_id")

    def stage_marker(self, book_id: str, stage_name: str) -> Path:
        """Marker file written when a per-book stage completes successfully."""
        safe_stage = safe_path_component(stage_name, kind="stage_name")
        return self.book_cache_dir(book_id) / f"{safe_stage}.done.json"

    def corpus_stage_marker(self, stage_name: str) -> Path:
        safe_stage = safe_path_component(stage_name, kind="stage_name")
        return self.cache_dir / "corpus" / f"{safe_stage}.done.json"


def ensure_layout(root: Path | str) -> OutputLayout:
    """Create the top-level outputs tree and return an :class:`OutputLayout`."""
    layout = OutputLayout(root=Path(root).resolve())
    for path in (
        layout.root,
        layout.corpus_dir,
        layout.books_dir,
        layout.cache_dir,
        layout.logs_dir,
        layout.corpus_dir / "similarity_matrices",
        layout.corpus_dir / "figures",
        layout.cache_dir / "corpus",
        layout.cache_dir / "books",
    ):
        path.mkdir(parents=True, exist_ok=True)
    return layout


def ensure_book_layout(layout: OutputLayout, book_id: str) -> dict[str, Path]:
    """Create the per-book subdirectory tree §31."""
    # Validate early so a bad book_id fails before any mkdir.
    safe_path_component(book_id, kind="book_id")
    dirs = {
        "root": layout.book_dir(book_id),
        "metadata": layout.book_metadata_dir(book_id),
        "source": layout.book_source_dir(book_id),
        "text": layout.book_text_dir(book_id),
        "analysis": layout.book_analysis_dir(book_id),
        "embeddings": layout.book_embeddings_dir(book_id),
        "quality": layout.book_quality_dir(book_id),
        "report": layout.book_report_dir(book_id),
        "report_figures": layout.book_report_dir(book_id) / "figures",
        "report_assets": layout.book_report_dir(book_id) / "assets",
        "cache": layout.book_cache_dir(book_id),
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


# Convenience path builders for common artifacts ---------------------------------

def embedding_array_path(layout: OutputLayout, book_id: str, level: str) -> Path:
    """Path for ``{level}_embeddings.npy`` (sentence/paragraph/chapter/book)."""
    safe_level = safe_path_component(level, kind="embedding level")
    name = f"{safe_level}_embeddings.npy" if safe_level != "book" else "book_embedding.npy"
    return layout.book_embeddings_dir(book_id) / name


def embedding_index_path(layout: OutputLayout, book_id: str) -> Path:
    return layout.book_embeddings_dir(book_id) / "embedding_index.parquet"


def analysis_parquet_path(layout: OutputLayout, book_id: str, name: str) -> Path:
    stem = name if name.endswith(".parquet") else f"{name}.parquet"
    # Reject path separators in the artifact name while allowing a single .parquet suffix.
    safe_path_component(stem.replace(".parquet", ""), kind="analysis artifact name")
    if "/" in stem or "\\" in stem or stem.startswith("."):
        raise ValueError(f"Invalid analysis artifact name: {name!r}")
    return layout.book_analysis_dir(book_id) / stem


def corpus_parquet_path(layout: OutputLayout, name: str) -> Path:
    stem = name if name.endswith(".parquet") else f"{name}.parquet"
    safe_path_component(stem.replace(".parquet", ""), kind="corpus artifact name")
    if "/" in stem or "\\" in stem or stem.startswith("."):
        raise ValueError(f"Invalid corpus artifact name: {name!r}")
    return layout.corpus_dir / stem
