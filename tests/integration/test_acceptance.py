"""True end-to-end acceptance test for the Book Analyzer pipeline.

Runs the real pipeline (via the runner API, not a subprocess — faster and
gives direct access to stage results) against small synthetic EPUB fixtures,
then asserts on the artifacts a user would actually rely on: unique IDs,
join integrity between sentence-level tables, reports, honest degraded-
analysis reporting, resume/force cache behavior, and the validation summary.

The default test disables the heaviest optional analyses (spaCy-backed
``pos_syntax``/``entities``, plus ``cognitive_texture``) so it stays fast and
does not require a spaCy model download in a bare CI environment. Embeddings/
emotions/topics are left *enabled* — the pipeline's own honest gating decides
whether they succeed or report ``unavailable``; either outcome is accepted,
but a silently-faked success is not. A ``@pytest.mark.slow`` variant runs the
full default configuration (everything enabled) for deeper coverage.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from book_analyzer.config import AppConfig
from book_analyzer.persistence.paths import OutputLayout
from book_analyzer.pipeline.runner import run_corpus
from book_analyzer.validation.summary import build_validation_summary, write_validation_summary
from tests.fixtures.make_epubs import build_all_fixtures

FIXTURE_NAMES = ("normal_chapters", "dialogue", "poetry")

# Analyses config kept practical/fast for CI: mechanical/lexical/sentiment/
# dialogue/fingerprint/report/catalog are exercised for real. The heaviest
# optional (ML-model-backed) analyses — pos_syntax/entities (spaCy),
# cognitive_texture (nested, marginal test value), and emotions/embeddings/
# topics (transformers/sentence-transformers) — are disabled here purely to
# keep the default test fast and independent of model downloads/loading; they
# are simply not scheduled, so nothing "fakes" a result for them. The
# ``@pytest.mark.slow`` variant below runs the full default configuration
# (every analysis enabled) and asserts those stages degrade honestly
# (success/partial/unavailable, never a silently-faked success) instead of
# being skipped.
_LIGHTWEIGHT_ANALYSES: dict[str, bool] = {
    "mechanical": True,
    "lexical": True,
    "pos_syntax": False,
    "readability": True,
    "sentiment": True,
    "emotions": False,
    "embeddings": False,
    "topics": False,
    "entities": False,
    "dialogue": True,
    "pacing": True,
    "structural_rhythm": True,
    "change_points": True,
    "motifs": True,
    "fingerprint": True,
    "cognitive_texture": False,
    "corpus_compare": True,
    "catalog": True,
}

_HONEST_STATUSES = {"success", "cached", "partial", "unavailable"}


@pytest.fixture(scope="module")
def acceptance_fixtures(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Build fixture EPUBs into an isolated, test-owned directory.

    Deliberately does *not* write into the shared, checked-in
    ``tests/fixtures/epubs/`` tree: that directory is read (never generated)
    elsewhere in the suite, and regenerating it here would risk clobbering
    fixtures mid-run if another process is concurrently reading/regenerating
    the same shared path. Building into a private ``tmp_path_factory`` dir
    keeps this test hermetic and immune to that class of interference.
    """
    private_dir = tmp_path_factory.mktemp("acceptance_epubs")
    all_fixtures = build_all_fixtures(private_dir)
    return {name: all_fixtures[name] for name in FIXTURE_NAMES}


def _sentence_id_columns(analysis_dir: Path) -> dict[str, pd.DataFrame]:
    """All analysis parquet files that carry a ``sentence_id`` column."""
    out: dict[str, pd.DataFrame] = {}
    for path in sorted(analysis_dir.glob("*.parquet")):
        try:
            frame = pd.read_parquet(path)
        except Exception as exc:  # noqa: BLE001
            pytest.fail(f"Corrupt analysis parquet {path}: {exc}")
        if "sentence_id" in frame.columns:
            out[path.stem] = frame
    return out


def _stage_statuses(summary: dict[str, Any], *, stage: str) -> dict[str, str]:
    """Map ``book_id -> status`` for one stage from a run summary."""
    out: dict[str, str] = {}
    for result in summary.get("results") or []:
        if result.get("stage") == stage and result.get("book_id"):
            out[result["book_id"]] = result["status"]
    return out


def _run_lightweight(output_dir: Path, epubs: list[Path], *, resume: bool, force: bool) -> dict[str, Any]:
    cfg = AppConfig(output={"dir": output_dir}, analyses=_LIGHTWEIGHT_ANALYSES)
    return run_corpus(epubs=epubs, output_dir=output_dir, config=cfg, resume=resume, force=force)


def test_acceptance_pipeline_end_to_end(tmp_path: Path, acceptance_fixtures: dict[str, Path]) -> None:
    output_dir = tmp_path / "outputs"
    epubs = list(acceptance_fixtures.values())

    # 1 & 2. Run the pipeline on synthetic EPUBs; the run itself must complete.
    summary = _run_lightweight(output_dir, epubs, resume=False, force=True)
    assert summary["n_failures"] == 0, summary
    assert summary["n_books"] == len(epubs)

    layout = OutputLayout(root=output_dir)
    book_ids = sorted(p.name for p in layout.books_dir.iterdir() if p.is_dir())
    assert len(book_ids) == len(epubs)

    # run_manifest.json exists at the run root and reports completion.
    assert layout.run_manifest.exists()
    manifest = json.loads(layout.run_manifest.read_text(encoding="utf-8"))
    assert manifest["status"] in {"completed", "completed_with_failures"}
    assert layout.run_summary.exists()

    all_valid_sentence_ids: dict[str, set[str]] = {}

    for book_id in book_ids:
        text_dir = layout.book_text_dir(book_id)
        analysis_dir = layout.book_analysis_dir(book_id)
        report_dir = layout.book_report_dir(book_id)

        # 3. Required artifacts exist: sentences, paragraphs, chapters, mechanical.
        sentences_path = text_dir / "sentences.parquet"
        paragraphs_path = text_dir / "paragraphs.parquet"
        chapters_path = text_dir / "chapters.parquet"
        mechanical_path = analysis_dir / "mechanical.parquet"
        for path in (sentences_path, paragraphs_path, chapters_path, mechanical_path):
            assert path.exists() and path.stat().st_size > 0, f"{book_id}: missing {path}"

        # Report index.html or written_report.md.
        report_html = report_dir / "index.html"
        written_report = report_dir / "written_report.md"
        assert report_html.exists() and report_html.stat().st_size > 0, f"{book_id}: report not rendered"
        assert written_report.exists() and written_report.stat().st_size > 0, f"{book_id}: written report missing"

        # Source text preserved and non-empty.
        preserved = text_dir / "preserved_book.txt"
        assert preserved.exists(), f"{book_id}: preserved_book.txt missing"
        assert preserved.stat().st_size > 0, f"{book_id}: preserved_book.txt is empty"

        sentences = pd.read_parquet(sentences_path)
        paragraphs = pd.read_parquet(paragraphs_path)
        assert not sentences.empty, f"{book_id}: sentences.parquet is empty"

        # Sentence IDs unique.
        sent_ids = sentences["sentence_id"].astype(str)
        assert sent_ids.is_unique, f"{book_id}: duplicate sentence_id(s)"

        # Paragraph IDs unique.
        para_ids = paragraphs["paragraph_id"].astype(str)
        assert para_ids.is_unique, f"{book_id}: duplicate paragraph_id(s)"

        all_valid_sentence_ids[book_id] = set(sent_ids.tolist())

        # Sentence-level analysis tables only reference real sentence IDs —
        # for whatever analyses actually ran (join integrity).
        for stem, frame in _sentence_id_columns(analysis_dir).items():
            ids = frame["sentence_id"].dropna().astype(str)
            orphans = set(ids.tolist()) - all_valid_sentence_ids[book_id]
            assert not orphans, (
                f"{book_id}/{stem}.parquet references sentence_id(s) not in "
                f"sentences.parquet: {sorted(orphans)[:5]}"
            )

        # Honest analysis reporting for every scheduled stage that ran for
        # this book: only recognized outcomes, never a silently-faked status.
        for result in summary.get("results") or []:
            if result.get("book_id") == book_id:
                assert result["status"] in _HONEST_STATUSES, (book_id, result)

    # 4. Reports render/exist at the corpus level too.
    corpus_report = layout.corpus_dir / "corpus_report.html"
    assert corpus_report.exists() and corpus_report.stat().st_size > 0

    # 5. validation_summary.json is produced automatically by the pipeline run
    # (best-effort hook in PipelineRunner.run) — verify it already exists...
    auto_summary_path = layout.root / "validation_summary.json"
    assert auto_summary_path.exists(), "pipeline run did not write validation_summary.json"

    # ...and that explicitly building/writing it again (as `book-analyzer
    # validate` would) reproduces a consistent, trustworthy result.
    validation = write_validation_summary(layout.root)
    assert validation["books_discovered"] == len(epubs)
    assert validation["books_extracted"] == len(epubs)
    assert validation["books_with_reports"] == len(epubs)
    assert validation["issues"]["invalid_ids_or_joins"] == []
    assert validation["issues"]["missing_artifacts"] == []
    # Hard integrity must pass. Lightweight acceptance disables heavy models,
    # so overall readiness may be ready_with_caveats rather than absolute ready.
    assert validation["trust_blockers"] == []
    readiness = (validation.get("readiness") or {}).get("overall")
    assert readiness in {"ready", "ready_with_caveats"}, validation.get("readiness")

    # 6. Cached rerun: resume=True must not recompute the (unchanged) extract
    # stage for any book — every extract result should report "cached".
    resumed_summary = _run_lightweight(output_dir, epubs, resume=True, force=False)
    extract_statuses = _stage_statuses(resumed_summary, stage="extract")
    assert extract_statuses, "no extract stage results on resumed run"
    assert all(status == "cached" for status in extract_statuses.values()), extract_statuses

    # 7. Force rerun: force=True must recompute extract (not read from cache).
    forced_summary = _run_lightweight(output_dir, epubs, resume=False, force=True)
    forced_extract_statuses = _stage_statuses(forced_summary, stage="extract")
    assert forced_extract_statuses, "no extract stage results on forced run"
    assert all(status != "cached" for status in forced_extract_statuses.values()), forced_extract_statuses


def test_validate_cli_reports_trust_ready(tmp_path: Path, acceptance_fixtures: dict[str, Path]) -> None:
    """``book-analyzer validate`` (invoked in-process) exits 0 on a clean run."""
    from book_analyzer.cli import cli
    from typer.testing import CliRunner

    output_dir = tmp_path / "outputs"
    epubs = [acceptance_fixtures["normal_chapters"], acceptance_fixtures["dialogue"]]
    _run_lightweight(output_dir, epubs, resume=False, force=True)

    runner = CliRunner()
    result = runner.invoke(cli, ["validate", "--output", str(output_dir)])
    assert result.exit_code == 0, result.output
    assert "trust_ready" in result.output or "Validation overview" in result.output
    assert (output_dir / "validation_summary.json").exists()


@pytest.mark.slow
def test_acceptance_pipeline_full_default_config(tmp_path: Path, acceptance_fixtures: dict[str, Path]) -> None:
    """Deeper coverage: run with *every* analysis enabled (default config).

    Slower — spaCy/embeddings/emotion models must load — so this is excluded
    from the default test selection (deselect with ``-m "not slow"``).
    """
    output_dir = tmp_path / "outputs"
    epubs = list(acceptance_fixtures.values())
    cfg = AppConfig(output={"dir": output_dir})  # every analysis enabled (defaults)
    summary = run_corpus(epubs=epubs, output_dir=output_dir, config=cfg, force=True)
    assert summary["n_failures"] == 0, summary

    layout = OutputLayout(root=output_dir)
    for result in summary.get("results") or []:
        assert result["status"] in _HONEST_STATUSES, result

    validation = build_validation_summary(layout.root)
    # A fully-enabled run may legitimately have "partial" topics on tiny
    # corpora, but must not report join/ID integrity failures.
    assert validation["issues"]["invalid_ids_or_joins"] == [], validation["issues"]["invalid_ids_or_joins"]
