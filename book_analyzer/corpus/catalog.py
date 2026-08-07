"""DuckDB catalog spanning the corpus.

Tables reference the same stable identifiers used in parquet/JSON artifacts so
file outputs and SQL queries join cleanly.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from book_analyzer.persistence.paths import OutputLayout
from book_analyzer.reporting._util import stringify_metadata

logger = logging.getLogger(__name__)

_DUCKDB_ERR: str | None = None
try:
    import duckdb

    _HAS_DUCKDB = True
except ImportError:
    duckdb = None  # type: ignore[assignment]
    _HAS_DUCKDB = False
    _DUCKDB_ERR = "duckdb is not installed"


def _stringify_field(value: Any) -> str | None:
    return stringify_metadata(value, default=None)


def _as_number(value: Any, default: int | float | None = None) -> int | float | None:
    """Coerce metadata / parquet scalars to int/float, unwrapping MetadataValue dicts."""
    from book_analyzer.reporting._util import unwrap_metadata_value

    if value is None:
        return default
    value = unwrap_metadata_value(value)
    if isinstance(value, dict):
        # Still a mapping after unwrap — not a number.
        return default
    try:
        if value is None or value == "":
            return default
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, (int, float)):
            return value
        # numpy scalars
        item = getattr(value, "item", None)
        if callable(item):
            try:
                value = item()
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    return value
            except Exception:  # noqa: BLE001
                pass
        text = str(value).strip()
        if not text:
            return default
        return float(text) if "." in text or "e" in text.lower() else int(text)
    except Exception:  # noqa: BLE001
        return default


def _coerce_float_vector(vector: Sequence[Any]) -> list[float]:
    """Flatten fingerprint vectors that may be bare floats or ``{value: ...}`` dicts."""
    out: list[float] = []
    for item in vector:
        if isinstance(item, Mapping):
            num = _as_number(
                item.get("value")
                if item.get("value") is not None
                else item.get("scaled_sqrt")
                if item.get("scaled_sqrt") is not None
                else item.get("normalized")
            )
        else:
            num = _as_number(item)
        if num is None:
            continue
        out.append(float(num))
    return out


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS books (
    book_id VARCHAR PRIMARY KEY,
    title VARCHAR,
    author VARCHAR,
    source_path VARCHAR,
    source_hash VARCHAR,
    n_words BIGINT,
    n_sentences BIGINT,
    language VARCHAR,
    status VARCHAR
);

CREATE TABLE IF NOT EXISTS sentences (
    sentence_id VARCHAR PRIMARY KEY,
    book_id VARCHAR,
    paragraph_id VARCHAR,
    chapter_id VARCHAR,
    position DOUBLE,
    text VARCHAR,
    n_chars INTEGER,
    n_words INTEGER
);

CREATE TABLE IF NOT EXISTS sentence_metrics (
    sentence_id VARCHAR,
    book_id VARCHAR,
    metric VARCHAR,
    value DOUBLE,
    PRIMARY KEY (sentence_id, metric)
);

CREATE TABLE IF NOT EXISTS entities (
    entity_id VARCHAR,
    book_id VARCHAR,
    sentence_id VARCHAR,
    text VARCHAR,
    label VARCHAR,
    start_char INTEGER,
    end_char INTEGER,
    normalized VARCHAR
);

-- Aggregate per-entity stats (frequency, span, alias confidence, associated
-- sentiment) derived from entities.parquet. Kept separate from the per-mention
-- ``entities`` table above so ``passages_with_entity`` can join mentions to
-- sentence text while corpus-wide entity summaries stay queryable here.
CREATE TABLE IF NOT EXISTS entity_stats (
    entity_id VARCHAR,
    book_id VARCHAR,
    canonical_name VARCHAR,
    label VARCHAR,
    frequency BIGINT,
    first_position DOUBLE,
    last_position DOUBLE,
    first_sentence_id VARCHAR,
    last_sentence_id VARCHAR,
    alias_confidence VARCHAR,
    compound_mean DOUBLE,
    compound_std DOUBLE,
    compound_count BIGINT
);

CREATE TABLE IF NOT EXISTS change_points (
    change_point_id VARCHAR,
    book_id VARCHAR,
    signal VARCHAR,
    position DOUBLE,
    chapter_id VARCHAR,
    score DOUBLE,
    kind VARCHAR,
    details VARCHAR
);

CREATE TABLE IF NOT EXISTS motifs (
    motif_id VARCHAR,
    book_id VARCHAR,
    kind VARCHAR,
    label VARCHAR,
    occurrence_id VARCHAR,
    sentence_id VARCHAR,
    chapter_id VARCHAR,
    position DOUBLE,
    score DOUBLE
);

CREATE TABLE IF NOT EXISTS fingerprints (
    book_id VARCHAR PRIMARY KEY,
    vector DOUBLE[],
    feature_names VARCHAR[],
    n_words BIGINT,
    meta VARCHAR
);

CREATE TABLE IF NOT EXISTS topics (
    assignment_id VARCHAR,
    book_id VARCHAR,
    unit_id VARCHAR,
    topic_id INTEGER,
    probability DOUBLE,
    status VARCHAR,
    chapter_id VARCHAR
);

CREATE TABLE IF NOT EXISTS book_comparisons (
    book_a VARCHAR,
    book_b VARCHAR,
    resemblance_type VARCHAR,
    score DOUBLE,
    length_weight DOUBLE,
    weighted_score DOUBLE,
    explanation VARCHAR
);

CREATE TABLE IF NOT EXISTS warnings (
    book_id VARCHAR,
    component VARCHAR,
    level VARCHAR,
    message VARCHAR,
    details VARCHAR
);
"""


@dataclass
class CatalogStatus:
    available: bool
    reason: str | None
    path: Path | None
    tables: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "reason": self.reason,
            "path": str(self.path) if self.path else None,
            "tables": self.tables,
        }


class CorpusCatalog:
    """Queryable DuckDB catalog over corpus artifacts."""

    def __init__(self, path: Path | str | OutputLayout) -> None:
        if isinstance(path, OutputLayout):
            self.path = path.catalog_db
            self.layout: OutputLayout | None = path
        else:
            self.path = Path(path)
            self.layout = None
        self._con: Any = None
        self.available = _HAS_DUCKDB
        self.reason = _DUCKDB_ERR

    def connect(self) -> Any:
        if not _HAS_DUCKDB:
            raise RuntimeError(self.reason or "duckdb unavailable")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self._con is None:
            self._con = duckdb.connect(str(self.path))
            self._con.execute(SCHEMA_SQL)
        return self._con

    def close(self) -> None:
        if self._con is not None:
            self._con.close()
            self._con = None

    def __enter__(self) -> CorpusCatalog:
        self.connect()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # --------------------------------------------------------------- ingest --

    def upsert_book(self, record: Mapping[str, Any]) -> None:
        con = self.connect()
        con.execute(
            """
            INSERT OR REPLACE INTO books
            (book_id, title, author, source_path, source_hash, n_words, n_sentences, language, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                record.get("book_id"),
                record.get("title"),
                record.get("author"),
                record.get("source_path"),
                record.get("source_hash"),
                record.get("n_words"),
                record.get("n_sentences"),
                record.get("language"),
                record.get("status", "ok"),
            ],
        )

    def load_sentences(self, book_id: str, frame: pd.DataFrame) -> int:
        if frame is None or frame.empty:
            return 0
        df = frame.copy()
        df["book_id"] = book_id
        cols = [
            "sentence_id",
            "book_id",
            "paragraph_id",
            "chapter_id",
            "position",
            "text",
            "n_chars",
            "n_words",
        ]
        for c in cols:
            if c not in df.columns:
                df[c] = None
        con = self.connect()
        con.execute("DELETE FROM sentences WHERE book_id = ?", [book_id])
        con.register("_tmp_sentences", df[cols])
        con.execute("INSERT INTO sentences SELECT * FROM _tmp_sentences")
        con.unregister("_tmp_sentences")
        return len(df)

    def load_sentence_metrics(self, book_id: str, frame: pd.DataFrame) -> int:
        """Expect long-form columns (sentence_id, metric, value) or a wide frame.

        Wide frames are melted into long form, but only *numeric* columns are
        eligible metrics — string/id columns (paragraph_id, chapter_id, text,
        kind, ...) previously flowed into the melt and DuckDB rejected them
        when casting the long-form ``value`` column to DOUBLE. That conversion
        failure was swallowed at debug level, so ``sentence_metrics`` silently
        stayed empty. Failures are now recorded, not hidden.

        Only the metric names being (re)loaded are deleted for this book, so
        calling this once per analysis file (mechanical, sentiment, emotions)
        accumulates metrics instead of each call wiping out the previous one.
        """
        if frame is None or frame.empty:
            return 0
        df = frame.copy()
        if not {"sentence_id", "metric", "value"}.issubset(df.columns):
            if "sentence_id" not in df.columns:
                logger.warning(
                    "load_sentence_metrics: no sentence_id column for book=%s (columns=%s); skipping",
                    book_id,
                    list(df.columns),
                )
                return 0
            id_cols = ["sentence_id"]
            numeric = df.drop(columns=id_cols).select_dtypes(include=["number", "bool"])
            value_cols = list(numeric.columns)
            if not value_cols:
                logger.warning(
                    "load_sentence_metrics: no numeric metric columns for book=%s (columns=%s); skipping",
                    book_id,
                    list(df.columns),
                )
                return 0
            df = pd.concat([df[id_cols], numeric], axis=1).melt(
                id_vars=id_cols,
                value_vars=value_cols,
                var_name="metric",
                value_name="value",
            )
            df["value"] = df["value"].astype(float)
        df["book_id"] = book_id
        con = self.connect()
        metric_names = sorted(df["metric"].dropna().unique().tolist())
        if metric_names:
            placeholders = ",".join(["?"] * len(metric_names))
            con.execute(
                f"DELETE FROM sentence_metrics WHERE book_id = ? AND metric IN ({placeholders})",
                [book_id, *metric_names],
            )
        cols = ["sentence_id", "book_id", "metric", "value"]
        con.register("_tmp_metrics", df[cols])
        con.execute("INSERT INTO sentence_metrics SELECT * FROM _tmp_metrics")
        con.unregister("_tmp_metrics")
        return len(df)

    def load_entities(self, book_id: str, frame: pd.DataFrame) -> int:
        if frame is None or frame.empty:
            return 0
        df = frame.copy()
        df["book_id"] = book_id
        cols = [
            "entity_id",
            "book_id",
            "sentence_id",
            "text",
            "label",
            "start_char",
            "end_char",
            "normalized",
        ]
        for c in cols:
            if c not in df.columns:
                df[c] = None
        if "entity_id" not in frame.columns or frame["entity_id"].isna().all():
            df["entity_id"] = [f"{book_id}__ent_{i:05d}" for i in range(len(df))]
        con = self.connect()
        con.execute("DELETE FROM entities WHERE book_id = ?", [book_id])
        con.register("_tmp_ent", df[cols])
        con.execute("INSERT INTO entities SELECT * FROM _tmp_ent")
        con.unregister("_tmp_ent")
        return len(df)

    def load_entity_stats(self, book_id: str, frame: pd.DataFrame) -> int:
        """Load aggregate per-entity stats (from ``entities.parquet``).

        Complements :meth:`load_entities`, which ingests per-mention rows
        (``entities_mentions.parquet``) so ``passages_with_entity`` can resolve
        mention text and sentence_id. This aggregate keeps frequency/sentiment
        rollups queryable without polluting the per-mention table with rows
        that have no ``text``/``sentence_id``.
        """
        if frame is None or frame.empty:
            return 0
        df = frame.copy()
        df["book_id"] = book_id
        cols = [
            "entity_id",
            "book_id",
            "canonical_name",
            "label",
            "frequency",
            "first_position",
            "last_position",
            "first_sentence_id",
            "last_sentence_id",
            "alias_confidence",
            "compound_mean",
            "compound_std",
            "compound_count",
        ]
        for c in cols:
            if c not in df.columns:
                df[c] = None
        con = self.connect()
        con.execute("DELETE FROM entity_stats WHERE book_id = ?", [book_id])
        con.register("_tmp_ent_stats", df[cols])
        con.execute("INSERT INTO entity_stats SELECT * FROM _tmp_ent_stats")
        con.unregister("_tmp_ent_stats")
        return len(df)

    def load_change_points(self, book_id: str, frame: pd.DataFrame) -> int:
        if frame is None or frame.empty:
            return 0
        df = frame.copy()
        df["book_id"] = book_id
        cols = [
            "change_point_id",
            "book_id",
            "signal",
            "position",
            "chapter_id",
            "score",
            "kind",
            "details",
        ]
        for c in cols:
            if c not in df.columns:
                df[c] = None
        # ``details`` is VARCHAR in schema; parquet may store empty structs/dicts.
        if "details" in df.columns:
            df["details"] = df["details"].map(
                lambda v: json.dumps(v, ensure_ascii=False, default=str)
                if isinstance(v, (dict, list))
                else v
            )
        if df["change_point_id"].isna().all():
            df["change_point_id"] = [f"{book_id}__cp_{i:04d}" for i in range(len(df))]
        con = self.connect()
        con.execute("DELETE FROM change_points WHERE book_id = ?", [book_id])
        con.register("_tmp_cp", df[cols])
        con.execute("INSERT INTO change_points SELECT * FROM _tmp_cp")
        con.unregister("_tmp_cp")
        return len(df)

    def load_motifs(self, book_id: str, frame: pd.DataFrame | list[dict[str, Any]]) -> int:
        if frame is None:
            return 0
        df = frame if isinstance(frame, pd.DataFrame) else pd.DataFrame(frame)
        if df.empty:
            return 0
        df = df.copy()
        df["book_id"] = book_id
        cols = [
            "motif_id",
            "book_id",
            "kind",
            "label",
            "occurrence_id",
            "sentence_id",
            "chapter_id",
            "position",
            "score",
        ]
        for c in cols:
            if c not in df.columns:
                df[c] = None
        con = self.connect()
        con.execute("DELETE FROM motifs WHERE book_id = ?", [book_id])
        con.register("_tmp_motifs", df[cols])
        con.execute("INSERT INTO motifs SELECT * FROM _tmp_motifs")
        con.unregister("_tmp_motifs")
        return len(df)

    def load_fingerprint(
        self,
        book_id: str,
        vector: Sequence[float],
        *,
        feature_names: Sequence[str] | None = None,
        n_words: int | None = None,
        meta: str | None = None,
    ) -> None:
        con = self.connect()
        values = _coerce_float_vector(vector)
        con.execute(
            """
            INSERT OR REPLACE INTO fingerprints
            (book_id, vector, feature_names, n_words, meta)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                book_id,
                values,
                list(feature_names) if feature_names else None,
                n_words,
                meta,
            ],
        )

    def load_topic_assignments(self, book_id: str, frame: pd.DataFrame) -> int:
        if frame is None or frame.empty:
            return 0
        df = frame.copy()
        df["book_id"] = book_id
        if "unit_id" not in df.columns:
            df["unit_id"] = df.get("id", df.get("sentence_id"))
        df["assignment_id"] = [
            f"{book_id}__ta_{i:06d}" for i in range(len(df))
        ]
        cols = [
            "assignment_id",
            "book_id",
            "unit_id",
            "topic_id",
            "probability",
            "status",
            "chapter_id",
        ]
        for c in cols:
            if c not in df.columns:
                df[c] = None
        con = self.connect()
        con.execute("DELETE FROM topics WHERE book_id = ?", [book_id])
        con.register("_tmp_topics", df[cols])
        con.execute("INSERT INTO topics SELECT * FROM _tmp_topics")
        con.unregister("_tmp_topics")
        return len(df)

    def load_comparisons(self, frame: pd.DataFrame) -> int:
        if frame is None or frame.empty:
            return 0
        cols = [
            "book_a",
            "book_b",
            "resemblance_type",
            "score",
            "length_weight",
            "weighted_score",
            "explanation",
        ]
        df = frame.copy()
        for c in cols:
            if c not in df.columns:
                df[c] = None
        con = self.connect()
        con.execute("DELETE FROM book_comparisons")
        con.register("_tmp_cmp", df[cols])
        con.execute("INSERT INTO book_comparisons SELECT * FROM _tmp_cmp")
        con.unregister("_tmp_cmp")
        return len(df)

    def load_warnings(self, book_id: str, rows: Sequence[Mapping[str, Any]] | None) -> int:
        """Replace all catalog ``warnings`` rows for *book_id* with *rows*.

        Accepts two row shapes so both real ingest sources feed this table
        (extraction warnings must be recorded, not silently dropped):

        * raw extraction-warning records as written to ``warnings.jsonl``
          (``code``, ``message``, ``severity``, ``details``, ``source_href``);
        * pre-normalized rows already carrying ``component``/``level``/
          ``message``/``details`` (e.g. catalog ingest failures).
        """
        con = self.connect()
        con.execute("DELETE FROM warnings WHERE book_id = ?", [book_id])
        if not rows:
            return 0
        normalized: list[dict[str, Any]] = []
        for r in rows:
            if not isinstance(r, Mapping):
                continue
            if "component" in r:
                component = str(r.get("component") or "catalog")
                level = str(r.get("level") or "warning")
                message = str(r.get("message") or "")
                details: Any = r.get("details")
            else:
                # Raw book.warnings-style record from warnings.jsonl.
                component = "extraction"
                level = str(r.get("severity") or "warning")
                message = str(r.get("message") or "")
                details = dict(r["details"]) if isinstance(r.get("details"), Mapping) else {}
                if r.get("code"):
                    details["code"] = r["code"]
                if r.get("source_href"):
                    details["source_href"] = r["source_href"]
            normalized.append(
                {
                    "book_id": book_id,
                    "component": component,
                    "level": level,
                    "message": message,
                    "details": json.dumps(details, ensure_ascii=False, default=str) if details else None,
                }
            )
        if not normalized:
            return 0
        cols = ["book_id", "component", "level", "message", "details"]
        df = pd.DataFrame(normalized)[cols]
        con.register("_tmp_warnings", df)
        con.execute("INSERT INTO warnings SELECT * FROM _tmp_warnings")
        con.unregister("_tmp_warnings")
        return len(df)

    def build_from_layout(self, layout: OutputLayout | None = None) -> CatalogStatus:
        """Scan ``outputs/books/*/`` and ingest available parquet artifacts."""
        if not _HAS_DUCKDB:
            return CatalogStatus(False, _DUCKDB_ERR, self.path, [])

        layout = layout or self.layout
        if layout is None:
            raise ValueError("OutputLayout required to build catalog from disk")

        self.connect()
        books_dir = layout.books_dir
        if not books_dir.exists():
            return CatalogStatus(True, "no books directory yet", self.path, self.list_tables())

        for book_dir in sorted(p for p in books_dir.iterdir() if p.is_dir()):
            book_id = book_dir.name
            try:
                self._ingest_book_dir(layout, book_id)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Catalog ingest failed for %s: %s", book_id, exc)
                # Record rather than silently drop: this book's
                # catalog rows may be partial, but the failure itself must be
                # queryable.
                try:
                    self.load_warnings(
                        book_id,
                        [
                            {
                                "component": "catalog.ingest",
                                "level": "error",
                                "message": f"Catalog ingest failed: {exc}",
                                "details": {
                                    "exception_type": type(exc).__name__,
                                    "partial_outputs": "other tables may hold partial data for this book",
                                },
                            }
                        ],
                    )
                except Exception:  # noqa: BLE001
                    logger.warning("Could not record catalog ingest failure for %s", book_id)

        # Corpus comparisons
        cmp_path = layout.corpus_dir / "book_comparisons.parquet"
        if cmp_path.exists():
            try:
                self.load_comparisons(pd.read_parquet(cmp_path))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed loading comparisons: %s", exc)

        return CatalogStatus(True, None, self.path, self.list_tables())

    def _ingest_book_dir(self, layout: OutputLayout, book_id: str) -> None:
        from book_analyzer.persistence.io import read_json, read_jsonl

        # Issues collected here are always persisted to the ``warnings`` table
        # at the end of this method — nothing is dropped at debug level and
        # silently lost.
        warning_rows: list[dict[str, Any]] = []

        def _record_issue(component: str, message: str, *, exc: BaseException | None = None) -> None:
            logger.warning("Catalog ingest issue (book=%s, %s): %s", book_id, component, message)
            warning_rows.append(
                {
                    "component": f"catalog.{component}",
                    "level": "error",
                    "message": message,
                    "details": {"exception_type": type(exc).__name__} if exc is not None else None,
                }
            )

        meta_path = layout.book_metadata_dir(book_id) / "book_metadata.json"
        meta = read_json(meta_path, default={}) or {}
        sent_path = layout.book_text_dir(book_id) / "sentences.parquet"
        n_sent = 0
        if sent_path.exists():
            sentences = pd.read_parquet(sent_path)
            n_sent = self.load_sentences(book_id, sentences)

        analysis = layout.book_analysis_dir(book_id)

        # book_metadata.json rarely carries n_words;
        # fall back to the mechanical stage's book-level word count so the
        # catalog (and any report rebuilt from it) doesn't show 0/None words.
        n_words = _as_number(meta.get("n_words"))
        if n_words is None:
            mech_book_path = analysis / "mechanical_book.parquet"
            if mech_book_path.exists():
                try:
                    mech_book = pd.read_parquet(mech_book_path)
                    if not mech_book.empty and "n_words" in mech_book.columns:
                        n_words = _as_number(mech_book.iloc[0]["n_words"])
                except Exception as exc:  # noqa: BLE001
                    _record_issue("mechanical_book", f"Failed reading mechanical_book.parquet: {exc}", exc=exc)

        self.upsert_book(
            {
                "book_id": book_id,
                "title": _stringify_field(meta.get("title")),
                "author": _stringify_field(
                    meta.get("author") or meta.get("authors") or meta.get("creators") or meta.get("creator")
                ),
                "source_path": meta.get("source_path"),
                "source_hash": meta.get("source_hash"),
                "n_words": n_words,
                "n_sentences": _as_number(meta.get("n_sentences"), default=n_sent),
                "language": _stringify_field(meta.get("language")),
                "status": meta.get("status", "ok"),
            }
        )

        for name, loader, component in (
            # Per-mention rows (sentence_id, text, label, start/end char) —
            # entities.parquet is the *aggregate* table and has none of these
            # columns, which previously left `entities.text` NULL for every
            # book.
            ("entities_mentions.parquet", self.load_entities, "entities"),
            ("entities.parquet", self.load_entity_stats, "entity_stats"),
            ("change_points.parquet", self.load_change_points, "change_points"),
            ("topics.parquet", self.load_topic_assignments, "topics"),
        ):
            path = analysis / name
            if path.exists():
                try:
                    loader(book_id, pd.read_parquet(path))
                except Exception as exc:  # noqa: BLE001
                    _record_issue(component, f"Failed loading {name}: {exc}", exc=exc)

        motifs_path = analysis / "motifs.json"
        if motifs_path.exists():
            try:
                data = read_json(motifs_path, default=[])
                if isinstance(data, dict):
                    data = data.get("occurrences") or data.get("motifs") or []
                self.load_motifs(book_id, data)
            except Exception as exc:  # noqa: BLE001
                _record_issue("motifs", f"Failed loading motifs.json: {exc}", exc=exc)

        # Mechanical / sentiment / emotion metrics, melted into long-form
        # sentence_metrics rows. Each call only replaces the metric names it
        # is about to (re)insert, so the three files accumulate rather than
        # each wiping out the previous file's metrics.
        for metric_file in ("mechanical.parquet", "sentiment.parquet", "emotions.parquet"):
            path = analysis / metric_file
            if path.exists():
                try:
                    frame = pd.read_parquet(path)
                    if "sentence_id" in frame.columns:
                        self.load_sentence_metrics(book_id, frame)
                except Exception as exc:  # noqa: BLE001
                    _record_issue(
                        "sentence_metrics",
                        f"Failed loading sentence metrics from {metric_file}: {exc}",
                        exc=exc,
                    )

        profile = analysis / "book_profile.json"
        if profile.exists():
            prof = read_json(profile, default={}) or {}
            fp = prof.get("fingerprint") or prof.get("stylistic_fingerprint")
            fp_path = analysis / "fingerprint.json"
            if fp_path.exists() and not fp:
                fp = read_json(fp_path, default={}) or {}
            try:
                if isinstance(fp, dict):
                    dims = fp.get("dimensions")
                    vec = fp.get("vector")
                    if isinstance(dims, list) and dims:
                        names = [
                            str(d.get("dimension") or d.get("name") or f"d{i}")
                            for i, d in enumerate(dims)
                            if isinstance(d, Mapping) and d.get("available") is not False
                        ]
                        values = _coerce_float_vector(
                            [
                                d
                                for d in dims
                                if isinstance(d, Mapping) and d.get("available") is not False
                            ]
                        )
                        self.load_fingerprint(
                            book_id,
                            values,
                            feature_names=names[: len(values)],
                            n_words=_as_number(prof.get("n_words")) or n_words,
                        )
                    elif isinstance(vec, list) and vec:
                        if isinstance(vec[0], Mapping):
                            names = [
                                str(d.get("dimension") or d.get("name") or f"d{i}")
                                for i, d in enumerate(vec)
                                if isinstance(d, Mapping)
                            ]
                            values = _coerce_float_vector(vec)
                            self.load_fingerprint(
                                book_id,
                                values,
                                feature_names=names[: len(values)],
                                n_words=_as_number(prof.get("n_words")) or n_words,
                            )
                        else:
                            self.load_fingerprint(
                                book_id,
                                _coerce_float_vector(vec),
                                n_words=_as_number(prof.get("n_words")) or n_words,
                            )
                    else:
                        numeric = {
                            k: float(v)
                            for k, v in fp.items()
                            if isinstance(v, (int, float)) and not isinstance(v, bool)
                        }
                        if numeric:
                            self.load_fingerprint(
                                book_id,
                                list(numeric.values()),
                                feature_names=list(numeric.keys()),
                                n_words=_as_number(prof.get("n_words")) or n_words,
                            )
                elif isinstance(fp, list) and fp:
                    self.load_fingerprint(
                        book_id,
                        _coerce_float_vector(fp),
                        n_words=_as_number(prof.get("n_words")) or n_words,
                    )
            except Exception as exc:  # noqa: BLE001
                _record_issue("fingerprint", f"Failed loading fingerprint: {exc}", exc=exc)

        # Extraction warnings.
        warnings_path = layout.book_quality_dir(book_id) / "warnings.jsonl"
        if warnings_path.exists():
            try:
                warning_rows.extend(r for r in read_jsonl(warnings_path) if isinstance(r, Mapping))
            except Exception as exc:  # noqa: BLE001
                _record_issue("warnings_jsonl", f"Failed reading warnings.jsonl: {exc}", exc=exc)

        self.load_warnings(book_id, warning_rows)

    # ---------------------------------------------------------------- query --

    def query(self, sql: str, params: Sequence[Any] | None = None) -> pd.DataFrame:
        con = self.connect()
        if params:
            return con.execute(sql, list(params)).df()
        return con.execute(sql).df()

    def list_tables(self) -> list[str]:
        if not _HAS_DUCKDB:
            return []
        try:
            con = self.connect()
            df = con.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
            ).df()
            return sorted(df["table_name"].tolist())
        except Exception:  # noqa: BLE001
            return []

    def highly_negative_sentences(
        self,
        *,
        threshold: float = -0.6,
        limit: int = 100,
    ) -> pd.DataFrame:
        return self.query(
            """
            SELECT s.book_id, s.sentence_id, s.chapter_id, s.text, m.value AS compound
            FROM sentence_metrics m
            JOIN sentences s ON s.sentence_id = m.sentence_id
            WHERE m.metric IN ('compound', 'sentiment_compound', 'vader_compound')
              AND m.value <= ?
            ORDER BY m.value ASC
            LIMIT ?
            """,
            [threshold, limit],
        )

    def sentences_for_topic(self, topic_id: int, *, limit: int = 200) -> pd.DataFrame:
        return self.query(
            """
            SELECT t.book_id, t.unit_id, t.topic_id, t.probability, t.status,
                   s.text, s.chapter_id
            FROM topics t
            LEFT JOIN sentences s ON s.sentence_id = t.unit_id
            WHERE t.topic_id = ? AND t.status = 'assigned'
            ORDER BY t.probability DESC NULLS LAST
            LIMIT ?
            """,
            [topic_id, limit],
        )

    def passages_with_entity(self, entity_text: str, *, limit: int = 200) -> pd.DataFrame:
        return self.query(
            """
            SELECT e.book_id, e.sentence_id, e.text AS entity, e.label, s.text AS sentence
            FROM entities e
            LEFT JOIN sentences s ON s.sentence_id = e.sentence_id
            WHERE lower(e.text) LIKE lower(?)
               OR lower(coalesce(e.normalized, '')) LIKE lower(?)
            LIMIT ?
            """,
            [f"%{entity_text}%", f"%{entity_text}%", limit],
        )

    def similar_fingerprints(self, book_id: str, *, limit: int = 10) -> pd.DataFrame:
        return self.query(
            """
            SELECT book_a, book_b, resemblance_type, weighted_score, explanation
            FROM book_comparisons
            WHERE resemblance_type IN ('stylistic', 'composite')
              AND (book_a = ? OR book_b = ?)
            ORDER BY weighted_score DESC
            LIMIT ?
            """,
            [book_id, book_id, limit],
        )

    def all_change_points(self, *, book_id: str | None = None) -> pd.DataFrame:
        if book_id:
            return self.query(
                "SELECT * FROM change_points WHERE book_id = ? ORDER BY position",
                [book_id],
            )
        return self.query("SELECT * FROM change_points ORDER BY book_id, position")

    def motif_occurrences(self, *, book_id: str | None = None) -> pd.DataFrame:
        if book_id:
            return self.query("SELECT * FROM motifs WHERE book_id = ?", [book_id])
        return self.query("SELECT * FROM motifs ORDER BY book_id, motif_id")

    def status(self) -> CatalogStatus:
        if not _HAS_DUCKDB:
            return CatalogStatus(False, _DUCKDB_ERR, self.path, [])
        return CatalogStatus(True, None, self.path, self.list_tables())


def availability() -> dict[str, Any]:
    return {"duckdb": _HAS_DUCKDB, "reason": _DUCKDB_ERR}


def build_catalog(outputs_dir: Path | str, db_path: Path | str | None = None) -> Path:
    """Load parquet/JSON artifacts under ``outputs_dir`` into a DuckDB catalog.

    Parameters
    ----------
    outputs_dir :
        Root outputs directory (contains ``books/``, ``corpus/``, etc.).
    db_path :
        Destination DuckDB path. Defaults to ``outputs_dir / catalog.duckdb``.

    Returns
    -------
    Path
        Path to the written catalog database.
    """
    outputs = Path(outputs_dir)
    dest = Path(db_path) if db_path is not None else outputs / "catalog.duckdb"
    if not _HAS_DUCKDB:
        raise RuntimeError(_DUCKDB_ERR or "duckdb is not installed")

    layout = OutputLayout(root=outputs)
    catalog = CorpusCatalog(dest)
    # Prefer layout-aware ingest when books_dir matches OutputLayout convention
    try:
        status = catalog.build_from_layout(layout)
        logger.info(
            "Catalog built at %s (tables=%s, available=%s)",
            dest,
            status.tables,
            status.available,
        )
    finally:
        catalog.close()

    # Also scan for loose parquet/json under outputs if books_dir is empty
    if layout.books_dir.exists():
        return dest

    # Fallback: ingest any *.parquet / *.json found under outputs
    _ingest_loose_files(catalog_path=dest, outputs=outputs)
    return dest


def query_catalog(db_path: Path | str, sql: str, params: Sequence[Any] | None = None) -> pd.DataFrame:
    """Run a SQL query against a DuckDB catalog and return a DataFrame."""
    if not _HAS_DUCKDB:
        raise RuntimeError(_DUCKDB_ERR or "duckdb is not installed")
    path = Path(db_path)
    con = duckdb.connect(str(path), read_only=True)
    try:
        if params:
            return con.execute(sql, list(params)).df()
        return con.execute(sql).df()
    finally:
        con.close()


def _ingest_loose_files(*, catalog_path: Path, outputs: Path) -> None:
    """Best-effort ingest of free-form parquet/json when layout is nonstandard."""
    catalog = CorpusCatalog(catalog_path)
    try:
        catalog.connect()
        for pq in outputs.rglob("*.parquet"):
            try:
                df = pd.read_parquet(pq)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Skip parquet %s: %s", pq, exc)
                continue
            name = pq.stem.lower()
            book_id = pq.parent.parent.name if pq.parent.name in {"analysis", "text"} else pq.parent.name
            try:
                if "sentence" in name and "sentence_id" in df.columns:
                    catalog.load_sentences(book_id, df)
                elif "entit" in name and "sentence_id" in df.columns:
                    # Per-mention file (e.g. entities_mentions.parquet) — has
                    # sentence_id/text/label, unlike the aggregate entities.parquet.
                    catalog.load_entities(book_id, df)
                elif "entit" in name:
                    catalog.load_entity_stats(book_id, df)
                elif "change_point" in name:
                    catalog.load_change_points(book_id, df)
                elif "topic" in name:
                    catalog.load_topic_assignments(book_id, df)
                elif "comparison" in name:
                    catalog.load_comparisons(df)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Loose ingest failed for %s: %s", pq, exc)
        for js in outputs.rglob("*.json"):
            if js.name not in {"motifs.json", "fingerprint.json", "book_profile.json"}:
                continue
            try:
                from book_analyzer.persistence.io import read_json

                data = read_json(js, default=None)
                book_id = js.parent.parent.name if js.parent.name == "analysis" else js.parent.name
                if js.name == "motifs.json" and data is not None:
                    if isinstance(data, dict):
                        data = data.get("occurrences") or data.get("motifs") or []
                    catalog.load_motifs(book_id, data)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Loose json ingest failed for %s: %s", js, exc)
    finally:
        catalog.close()

