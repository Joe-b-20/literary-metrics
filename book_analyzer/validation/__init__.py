"""Post-hoc validation of existing Book Analyzer outputs.

This package never recomputes analyses. It only inspects artifacts already
written under an ``outputs/`` directory (parquet, JSON, JSONL, the DuckDB
catalog) and reports on their internal consistency: missing/corrupt files,
join integrity between sentence-level tables, embedding/index alignment,
honest degraded-analysis reporting, and corpus-level comparison coverage.

Entry points:

* :func:`book_analyzer.validation.summary.build_validation_summary`
* :func:`book_analyzer.validation.summary.write_validation_summary`
* individual check functions in :mod:`book_analyzer.validation.checks`
"""

from __future__ import annotations

from book_analyzer.validation.summary import (
    build_validation_summary,
    write_validation_summary,
)

__all__ = ["build_validation_summary", "write_validation_summary"]
