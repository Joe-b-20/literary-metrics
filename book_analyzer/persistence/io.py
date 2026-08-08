"""Atomic persistence helpers for parquet, JSON, JSONL, and NumPy arrays.

All write operations stage to a temporary sibling file and rename into place so
interrupted runs never leave partially-written artifacts that look complete.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

try:
    import pandas as pd

    _HAS_PANDAS = True
except ImportError:  # pragma: no cover
    pd = None  # type: ignore[assignment]
    _HAS_PANDAS = False

try:
    import pyarrow as pa
    import pyarrow.parquet as pq

    _HAS_PYARROW = True
except ImportError:  # pragma: no cover
    pa = None  # type: ignore[assignment]
    pq = None  # type: ignore[assignment]
    _HAS_PYARROW = False


class PersistenceError(RuntimeError):
    """Raised when an atomic write or read fails."""


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _temp_path_for(target: Path) -> Path:
    """Create an exclusive temp file in the same directory as *target*."""
    _ensure_parent(target)
    fd, name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    os.close(fd)
    return Path(name)


def _fsync_dir(path: Path) -> None:
    """Best-effort directory fsync so the rename itself survives a crash."""
    try:
        dir_fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def _replace_atomic(tmp: Path, target: Path) -> None:
    """Replace *target* with *tmp*, fsyncing the temp file first when possible."""
    # Durability: flush file data before the rename so a crash cannot leave a
    # zero-length or truncated final path that looks complete.
    try:
        with tmp.open("rb+") as fh:
            fh.flush()
            os.fsync(fh.fileno())
    except OSError:
        logger.debug("Could not fsync temp file %s before replace", tmp, exc_info=True)
    os.replace(tmp, target)
    _fsync_dir(target.parent)


def atomic_write_bytes(path: Path | str, data: bytes) -> Path:
    """Atomically write raw bytes to *path*."""
    target = Path(path)
    tmp = _temp_path_for(target)
    try:
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
        _fsync_dir(target.parent)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return target


def atomic_write_text(
    path: Path | str,
    text: str,
    *,
    encoding: str = "utf-8",
) -> Path:
    """Atomically write text to *path*."""
    return atomic_write_bytes(Path(path), text.encode(encoding))


def write_json(
    path: Path | str,
    obj: Any,
    *,
    indent: int | None = 2,
    sort_keys: bool = True,
) -> Path:
    """Atomically write a JSON document."""
    payload = json.dumps(obj, indent=indent, sort_keys=sort_keys, default=_json_default)
    if indent is not None:
        payload = payload + "\n"
    return atomic_write_text(path, payload)


def read_json(path: Path | str, default: Any = None) -> Any:
    """Read a JSON document; return *default* if the file is missing or empty.

    Corrupt JSON still raises ``json.JSONDecodeError`` so callers that need to
    treat corruption as a soft miss (e.g. cache markers) can catch it.
    """
    p = Path(path)
    if not p.exists() or not p.is_file() or p.stat().st_size == 0:
        return default
    with p.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def write_jsonl(path: Path | str, records: Iterable[Mapping[str, Any]]) -> Path:
    """Atomically write a JSON Lines file."""
    target = Path(path)
    tmp = _temp_path_for(target)
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(dict(rec), default=_json_default, sort_keys=True))
                fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
        _fsync_dir(target.parent)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return target


def read_jsonl(path: Path | str) -> Iterator[dict[str, Any]]:
    """Yield records from a JSONL file (empty iterator if missing)."""
    p = Path(path)
    if not p.exists() or not p.is_file() or p.stat().st_size == 0:
        return
        yield  # pragma: no cover — makes this a generator
    with p.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise PersistenceError(
                    f"Invalid JSONL at {p}:{line_no}: {exc}"
                ) from exc
            if not isinstance(obj, dict):
                raise PersistenceError(
                    f"JSONL record at {p}:{line_no} must be an object, got {type(obj).__name__}"
                )
            yield obj


def append_jsonl(path: Path | str, record: Mapping[str, Any]) -> Path:
    """Append a single JSONL record (not atomic for the whole file; use for logs)."""
    target = Path(path)
    _ensure_parent(target)
    line = json.dumps(dict(record), default=_json_default, sort_keys=True) + "\n"
    with target.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
    return target


def write_npy(path: Path | str, array: np.ndarray) -> Path:
    """Atomically write a NumPy ``.npy`` array."""
    target = Path(path)
    tmp = _temp_path_for(target)
    try:
        # Pass a file object so np.save does not append an extra ``.npy``.
        with tmp.open("wb") as fh:
            np.save(fh, np.asarray(array))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
        _fsync_dir(target.parent)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return target


def read_npy(path: Path | str) -> np.ndarray:
    """Load a NumPy ``.npy`` array."""
    return np.load(Path(path))


def sanitize_frame_for_parquet(frame: pd.DataFrame) -> pd.DataFrame:
    """Flatten empty/nested struct-like object columns so PyArrow can write parquet.

    Empty dicts become ``None`` (PyArrow rejects struct columns with no child
    fields). Non-empty dicts/lists are JSON-stringified for a stable string
    column rather than a fragile nested struct schema.
    """
    if not _HAS_PANDAS:
        raise PersistenceError("pandas is required to sanitize parquet frames")
    out = frame.copy()
    for col in out.columns:
        series = out[col]
        if not pd.api.types.is_object_dtype(series):
            # Still check for arrow-backed empty structs masquerading as other dtypes.
            sample = series.dropna().head(8)
            if sample.empty:
                continue
            if not any(isinstance(v, (dict, list)) for v in sample.tolist()):
                continue

        def _cell(v: Any) -> Any:
            if isinstance(v, dict):
                if not v:
                    return None
                return json.dumps(v, ensure_ascii=False, default=str)
            if isinstance(v, list):
                if not v:
                    return None
                if any(isinstance(x, (dict, list)) for x in v):
                    return json.dumps(v, ensure_ascii=False, default=str)
            return v

        # Build the replacement column explicitly as an object-dtype Series
        # rather than via Series.map(). Pandas' default string-dtype
        # inference (future.infer_string, on by default since pandas 3.0)
        # kicks in on map()/apply() results that look string-like and
        # silently rewrites our sentinel ``None`` cells as NaN, which then
        # fails identity/type checks downstream (e.g. ``is None``).
        out[col] = pd.Series(
            [_cell(v) for v in series], index=series.index, dtype=object
        )
    return out


def write_parquet(path: Path | str, data: Any, *, index: bool = False) -> Path:
    """Atomically write a parquet table from a DataFrame or record list."""
    if not _HAS_PANDAS:
        raise PersistenceError("pandas is required to write parquet files")
    target = Path(path)
    if isinstance(data, pd.DataFrame):
        frame = data
    else:
        frame = pd.DataFrame(data)

    frame = sanitize_frame_for_parquet(frame)

    tmp = _temp_path_for(target)
    try:
        if _HAS_PYARROW:
            table = pa.Table.from_pandas(frame, preserve_index=index)
            pq.write_table(table, tmp)
        else:
            frame.to_parquet(tmp, index=index)
        _replace_atomic(tmp, target)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return target


def read_parquet(path: Path | str) -> Any:
    """Read a parquet file into a pandas DataFrame."""
    if not _HAS_PANDAS:
        raise PersistenceError("pandas is required to read parquet files")
    p = Path(path)
    if not p.exists() or not p.is_file() or p.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_parquet(p)


def write_embeddings_bundle(
    embeddings_path: Path | str,
    index_path: Path | str,
    embeddings: np.ndarray,
    ids: Sequence[str],
    *,
    level: str,
    extra_index_columns: Mapping[str, Sequence[Any]] | None = None,
) -> dict[str, Path]:
    """Write ``.npy`` embeddings plus an ``embedding_index`` parquet row map.

    Parameters
    ----------
    embeddings:
        2-D float array shaped ``(n, dim)``.
    ids:
        Stable text identifiers aligned with embedding rows.
    level:
        Unit level label stored in the index (``sentence``, ``paragraph``, …).

    Notes
    -----
    Both artifacts are written atomically individually. If the index write
    fails after the array write succeeds, the ``.npy`` may exist without a
    matching index — callers should treat that as an incomplete stage.
    """
    arr = np.asarray(embeddings, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise PersistenceError(
            f"embeddings must be 1-D or 2-D, got shape {arr.shape}"
        )
    if arr.shape[0] != len(ids):
        raise PersistenceError(
            f"embeddings rows ({arr.shape[0]}) != ids length ({len(ids)})"
        )

    records: dict[str, list[Any]] = {
        "row": list(range(len(ids))),
        "id": list(ids),
        "level": [level] * len(ids),
    }
    if extra_index_columns:
        for key, values in extra_index_columns.items():
            if len(values) != len(ids):
                raise PersistenceError(
                    f"extra column {key!r} length {len(values)} != {len(ids)}"
                )
            records[key] = list(values)

    # Write the index first so a crash mid-bundle leaves the index without
    # embeddings (detectable) rather than embeddings without an index map.
    idx_path = write_parquet(index_path, records)
    npy_path = write_npy(embeddings_path, arr)
    return {"embeddings": npy_path, "index": idx_path}


def file_exists_nonempty(path: Path | str) -> bool:
    p = Path(path)
    try:
        return p.is_file() and p.stat().st_size > 0
    except OSError:
        return False


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, set):
        return sorted(obj)
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")
