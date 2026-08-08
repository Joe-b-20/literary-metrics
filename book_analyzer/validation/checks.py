"""Individual, best-effort checks over already-written Book Analyzer outputs.

Every function here is read-only and defensive: a missing or corrupt file is
reported as a structured result, never raised past this module (callers —
:mod:`book_analyzer.validation.summary` and the ``book-analyzer validate`` CLI
— decide how to aggregate/act on issues). No analysis is recomputed; these
checks only inspect what is already on disk.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from book_analyzer.persistence.paths import OutputLayout

logger = logging.getLogger(__name__)

try:
    import pandas as pd

    _HAS_PANDAS = True
except ImportError:  # pragma: no cover
    pd = None  # type: ignore[assignment]
    _HAS_PANDAS = False

_EMBEDDING_LEVELS = ("sentence", "paragraph", "chapter", "book")


# --------------------------------------------------------------------------- IO


def read_json_safe(path: Path) -> tuple[dict[str, Any] | list[Any] | None, str | None]:
    """Read a JSON file, returning ``(data, error)``. Never raises."""
    if not path.exists():
        return None, None
    if not path.is_file():
        return None, f"not a regular file: {path}"
    try:
        if path.stat().st_size == 0:
            return None, f"empty file: {path}"
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh), None
    except Exception as exc:  # noqa: BLE001
        return None, f"corrupt JSON at {path}: {exc}"


def read_parquet_safe(path: Path) -> tuple[Any | None, str | None]:
    """Read a parquet file into a DataFrame, returning ``(frame, error)``."""
    if not _HAS_PANDAS:
        return None, "pandas not installed"
    if not path.exists():
        return None, None
    if not path.is_file() or path.stat().st_size == 0:
        return None, f"empty or missing parquet file: {path}"
    try:
        return pd.read_parquet(path), None
    except Exception as exc:  # noqa: BLE001
        return None, f"corrupt parquet at {path}: {exc}"


# ------------------------------------------------------------------ discovery


def list_book_ids(layout: OutputLayout) -> list[str]:
    """Book ids with a directory under ``books/`` (best-effort; sorted)."""
    if not layout.books_dir.is_dir():
        return []
    return sorted(p.name for p in layout.books_dir.iterdir() if p.is_dir())


def discovered_book_count(layout: OutputLayout) -> tuple[int, list[str]]:
    """Books the last run *intended* to process, from ``run_manifest.json``.

    Falls back to the count of book directories on disk when no manifest is
    present (e.g. outputs were produced by a very old run or copied in).
    """
    manifest, _err = read_json_safe(layout.run_manifest)
    if isinstance(manifest, dict) and isinstance(manifest.get("books"), list):
        ids = [str(b.get("book_id")) for b in manifest["books"] if isinstance(b, dict)]
        if ids:
            return len(ids), ids
    ids = list_book_ids(layout)
    return len(ids), ids


# --------------------------------------------------------------- extraction


def check_structure(extraction_report: dict[str, Any] | None) -> dict[str, Any]:
    """Summarize structure-confidence signals from ``extraction_report.json``."""
    if not isinstance(extraction_report, dict):
        return {
            "overall_confidence": None,
            "structure_status": None,
            "chapter_sentence_coverage_ratio": None,
            "chapter_vs_sentence_char_ratio": None,
            "null_chapter_id_fraction": None,
            "available": False,
        }
    gate = extraction_report.get("structure_gate") or {}
    return {
        "overall_confidence": extraction_report.get("overall_confidence"),
        "structure_status": extraction_report.get("structure_status"),
        "chapter_sentence_coverage_ratio": gate.get("chapter_sentence_coverage_ratio"),
        "chapter_vs_sentence_char_ratio": gate.get("chapter_vs_sentence_char_ratio"),
        "null_chapter_id_fraction": gate.get("null_chapter_id_fraction"),
        "topology": gate.get("topology") or {},
        "structure_failure_reasons": gate.get("structure_failure_reasons") or [],
        "available": True,
    }


def check_source_coverage_warnings(extraction_report: dict[str, Any] | None) -> list[str]:
    """Flag signals of lost/under-covered source text.

    Looks at explicit ``possible_missing_content`` entries plus low chapter
    coverage/char ratios recorded in ``structure_gate``.
    """
    if not isinstance(extraction_report, dict):
        return []
    warnings: list[str] = []
    checks = extraction_report.get("checks") or {}
    missing = checks.get("possible_missing_content") or []
    if missing:
        warnings.append(f"{len(missing)} possible_missing_content flag(s)")
    gate = extraction_report.get("structure_gate") or {}
    coverage = gate.get("chapter_sentence_coverage_ratio")
    if isinstance(coverage, (int, float)) and coverage < 0.5:
        warnings.append(f"low chapter_sentence_coverage_ratio={coverage:.3f}")
    char_ratio = gate.get("chapter_vs_sentence_char_ratio")
    if isinstance(char_ratio, (int, float)) and char_ratio < 0.5:
        warnings.append(f"low chapter_vs_sentence_char_ratio={char_ratio:.3f}")
    for reason in gate.get("structure_failure_reasons") or []:
        warnings.append(f"structure_failure_reason:{reason}")
    return warnings


def check_duplicated_text_warning_count(extraction_report: dict[str, Any] | None) -> int:
    """Count duplicate-content paragraph groups detected during extraction."""
    if not isinstance(extraction_report, dict):
        return 0
    checks = extraction_report.get("checks") or {}
    dups = checks.get("duplicates") or []
    return len(dups) if isinstance(dups, list) else 0


def check_excluded_text_fraction(extraction_report: dict[str, Any] | None) -> float | None:
    """Fraction of preserved paragraphs excluded from analysis."""
    if not isinstance(extraction_report, dict):
        return None
    n_excluded = extraction_report.get("n_excluded")
    n_paragraphs_preserved = extraction_report.get("n_paragraphs_preserved")
    if n_paragraphs_preserved in (None, 0) or n_excluded is None:
        return None
    total = n_paragraphs_preserved + n_excluded
    if not total:
        return None
    try:
        return float(n_excluded) / float(total)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


# --------------------------------------------------------------------- text


def check_source_text_preserved(text_dir: Path) -> dict[str, Any]:
    """Verify ``preserved_book.txt`` exists and carries real content."""
    path = text_dir / "preserved_book.txt"
    if not path.exists():
        return {"present": False, "n_chars": 0, "path": str(path)}
    try:
        n_chars = path.stat().st_size
    except OSError:
        n_chars = 0
    return {"present": True, "n_chars": n_chars, "path": str(path)}


def check_id_uniqueness(frame: Any, id_col: str) -> dict[str, Any]:
    """Uniqueness of *id_col* in a DataFrame; safe for ``None``/empty frames."""
    if frame is None or not _HAS_PANDAS or getattr(frame, "empty", True):
        return {"available": False, "unique": True, "n": 0, "n_duplicated": 0, "examples": []}
    if id_col not in frame.columns:
        return {"available": False, "unique": True, "n": 0, "n_duplicated": 0, "examples": []}
    ids = frame[id_col].astype(str)
    n = len(ids)
    dup_mask = ids.duplicated(keep=False)
    n_duplicated = int(dup_mask.sum())
    examples = sorted(set(ids[dup_mask].tolist()))[:10]
    return {
        "available": True,
        "unique": n_duplicated == 0,
        "n": n,
        "n_duplicated": n_duplicated,
        "examples": examples,
    }


# ------------------------------------------------------------------ analysis


def analysis_parquet_files(analysis_dir: Path) -> list[Path]:
    if not analysis_dir.is_dir():
        return []
    return sorted(analysis_dir.glob("*.parquet"))


def check_orphan_ids(
    frame: Any,
    valid_ids: set[str],
    *,
    id_col: str = "sentence_id",
) -> dict[str, Any]:
    """Count rows in *frame* whose *id_col* value is not in *valid_ids*."""
    if frame is None or not _HAS_PANDAS or getattr(frame, "empty", True):
        return {"checked": False, "n_rows": 0, "n_orphans": 0, "examples": []}
    if id_col not in frame.columns:
        return {"checked": False, "n_rows": len(frame), "n_orphans": 0, "examples": []}
    ids = frame[id_col].dropna().astype(str)
    orphan_mask = ~ids.isin(valid_ids)
    orphans = sorted(set(ids[orphan_mask].tolist()))
    return {
        "checked": True,
        "n_rows": len(frame),
        "n_orphans": len(orphans),
        "examples": orphans[:10],
    }


def analysis_row_counts(analysis_dir: Path) -> dict[str, int]:
    """Row count per analysis parquet stem (best-effort; skips unreadable files)."""
    counts: dict[str, int] = {}
    for path in analysis_parquet_files(analysis_dir):
        frame, err = read_parquet_safe(path)
        if err:
            continue
        counts[path.stem] = 0 if frame is None else len(frame)
    return counts


def check_analysis_meta_statuses(analysis_dir: Path) -> dict[str, list[str]]:
    """Classify each ``{stem}_meta.json`` by its recorded analysis status."""
    out: dict[str, list[str]] = {"unavailable": [], "partial": [], "failed": []}
    if not analysis_dir.is_dir():
        return out
    for path in sorted(analysis_dir.glob("*_meta.json")):
        stem = path.name[: -len("_meta.json")]
        blob, err = read_json_safe(path)
        if err or not isinstance(blob, dict):
            continue
        inner = blob.get("meta") if isinstance(blob.get("meta"), dict) else blob
        if not isinstance(inner, dict):
            continue
        status = inner.get("status")
        if status in ("unavailable", "empty"):
            out["unavailable"].append(stem)
        elif status in ("partial", "ok_with_failures", "ok_with_limitations", "truncated"):
            out["partial"].append(stem)
        elif status == "failed":
            out["failed"].append(stem)
        elif inner.get("available") is False and status is None:
            out["unavailable"].append(stem)
    return out


# ---------------------------------------------------------------- embeddings


def check_embeddings_alignment(embeddings_dir: Path) -> dict[str, Any]:
    """Per-level check that ``n`` embeddings == index rows == ``.npy`` rows."""
    result: dict[str, Any] = {}
    index_frame, index_err = read_parquet_safe(embeddings_dir / "embedding_index.parquet")

    for level in _EMBEDDING_LEVELS:
        npy_name = "book_embedding.npy" if level == "book" else f"{level}_embeddings.npy"
        meta_name = f"{level}_embeddings_meta.json"
        npy_path = embeddings_dir / npy_name
        meta_path = embeddings_dir / meta_name

        meta, meta_err = read_json_safe(meta_path)
        if meta is None and meta_err is None:
            # Level not produced for this book (e.g. no chapters) — not an error.
            continue

        entry: dict[str, Any] = {
            "meta_present": meta is not None,
            "meta_error": meta_err,
            "available": bool(meta.get("available")) if isinstance(meta, dict) else None,
            "n_meta": meta.get("n") if isinstance(meta, dict) else None,
        }

        n_npy: int | None = None
        if npy_path.exists():
            try:
                import numpy as np

                arr = np.load(npy_path, mmap_mode="r")
                n_npy = int(arr.shape[0]) if arr.ndim >= 1 else 1
            except Exception as exc:  # noqa: BLE001
                entry["npy_error"] = f"corrupt embeddings array at {npy_path}: {exc}"
        entry["n_npy"] = n_npy
        entry["npy_present"] = npy_path.exists()

        n_index: int | None = None
        if index_frame is not None and "level" in index_frame.columns:
            n_index = int((index_frame["level"] == level).sum())
        elif index_frame is not None and level == "sentence":
            n_index = len(index_frame)
        entry["n_index"] = n_index
        entry["index_error"] = index_err

        expected = [v for v in (entry["n_meta"], n_npy, n_index) if v is not None]
        entry["aligned"] = len(set(expected)) <= 1
        result[level] = entry

    return result


# --------------------------------------------------------------------- report


def check_report_presence(report_dir: Path) -> dict[str, Any]:
    html = report_dir / "index.html"
    written = report_dir / "written_report.md"
    return {
        "html_present": html.exists() and html.stat().st_size > 0,
        "written_present": written.exists() and written.stat().st_size > 0,
    }


# ---------------------------------------------------------------- cache/mtime


def check_stale_cache_hint(source_path: str | None, artifact_path: Path) -> str | None:
    """Best-effort hint that a source EPUB changed after outputs were built."""
    if not source_path:
        return None
    src = Path(source_path)
    if not src.exists() or not artifact_path.exists():
        return None
    try:
        if src.stat().st_mtime > artifact_path.stat().st_mtime:
            return (
                f"source {src} modified after artifact {artifact_path.name} was written; "
                "outputs may be stale — rerun with --force"
            )
    except OSError:
        return None
    return None


# -------------------------------------------------------------------- catalog


def check_catalog_duckdb(db_path: Path) -> dict[str, Any]:
    """Open the DuckDB catalog read-only and list tables + row counts."""
    if not db_path.exists():
        return {"present": False, "available": False, "reason": None, "tables": {}, "error": None}
    try:
        import duckdb
    except ImportError:
        return {
            "present": True,
            "available": False,
            "reason": "duckdb is not installed",
            "tables": {},
            "error": None,
        }
    try:
        con = duckdb.connect(str(db_path), read_only=True)
    except Exception as exc:  # noqa: BLE001
        return {
            "present": True,
            "available": False,
            "reason": None,
            "tables": {},
            "error": f"failed to open catalog: {exc}",
        }
    try:
        names = con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
        ).fetchall()
        tables: dict[str, int] = {}
        for (name,) in names:
            try:
                (count,) = con.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()  # noqa: S608
                tables[name] = int(count)
            except Exception as exc:  # noqa: BLE001
                tables[name] = -1
                logger.debug("catalog row count failed for %s: %s", name, exc)
        return {"present": True, "available": True, "reason": None, "tables": tables, "error": None}
    except Exception as exc:  # noqa: BLE001
        return {
            "present": True,
            "available": False,
            "reason": None,
            "tables": {},
            "error": f"failed to query catalog: {exc}",
        }
    finally:
        con.close()


# --------------------------------------------------------------------- corpus


def check_corpus_axes(similarity_dir: Path) -> dict[str, Any]:
    """Off-diagonal non-NaN coverage for each corpus similarity matrix."""
    axes: dict[str, Any] = {}
    if not similarity_dir.is_dir():
        return axes
    for path in sorted(similarity_dir.glob("*.parquet")):
        frame, err = read_parquet_safe(path)
        if err:
            axes[path.stem] = {"error": err}
            continue
        if frame is None or frame.empty:
            axes[path.stem] = {"n_books": 0, "off_diagonal_non_nan_fraction": None}
            continue
        import numpy as np

        values = frame.to_numpy(dtype=float, na_value=np.nan)
        n = values.shape[0]
        if n <= 1:
            axes[path.stem] = {"n_books": n, "off_diagonal_non_nan_fraction": None}
            continue
        off_diag_mask = ~np.eye(n, dtype=bool)
        off_diag = values[off_diag_mask]
        non_nan_fraction = float(np.mean(~np.isnan(off_diag))) if off_diag.size else None
        axes[path.stem] = {"n_books": n, "off_diagonal_non_nan_fraction": non_nan_fraction}
    return axes
