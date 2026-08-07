"""Unit tests for pipeline correctness: cache slices, book filter, depends_on."""

from __future__ import annotations

from pathlib import Path

import pytest
from book_analyzer.config import AppConfig, CacheConfig
from book_analyzer.pipeline.runner import (
    BookFilterError,
    BookJob,
    PipelineRunner,
    filter_book_jobs,
)
from book_analyzer.pipeline.stages import StageName, StageResult, StageSpec, get_stage


def test_extract_config_slice_includes_segmentation(tmp_path: Path) -> None:
    cfg = AppConfig(output={"dir": tmp_path / "out"})
    runner = PipelineRunner(config=cfg, force=True)
    extract = get_stage(StageName.EXTRACT)
    assert "segmentation" in extract.config_sections
    sliced = runner._stage_config_slice(extract)
    assert "segmentation" in sliced
    assert sliced["segmentation"]["merge_hyphenation"] == cfg.segmentation.merge_hyphenation


def test_sentiment_config_slice_includes_smoothing(tmp_path: Path) -> None:
    cfg = AppConfig(output={"dir": tmp_path / "out"})
    runner = PipelineRunner(config=cfg, force=True)
    sentiment = get_stage(StageName.SENTIMENT)
    assert "smoothing" in sentiment.config_sections
    sliced = runner._stage_config_slice(sentiment)
    assert "smoothing" in sliced
    assert sliced["smoothing"]["window"] == cfg.smoothing.window


def test_invalidate_on_config_change_flag_gates_slice(tmp_path: Path) -> None:
    cfg = AppConfig(
        output={"dir": tmp_path / "out"},
        cache=CacheConfig(invalidate_on_config_change=False),
    )
    runner = PipelineRunner(config=cfg, force=True)
    extract = get_stage(StageName.EXTRACT)
    sliced = runner._stage_config_slice(extract)
    assert "segmentation" not in sliced
    assert sliced["stage"] == "extract"


def test_filter_book_jobs_case_insensitive() -> None:
    books = [
        BookJob(book_id="Animal_Farm_abc", source_path=Path("/lib/Animal_Farm.epub"), source_hash="h1"),
        BookJob(book_id="Candide_xyz", source_path=Path("/lib/Candide-2.epub"), source_hash="h2"),
    ]
    selected = filter_book_jobs(books, ["animal_farm"])
    assert len(selected) == 1
    assert selected[0].book_id == "Animal_Farm_abc"

    selected2 = filter_book_jobs(books, ["CANDIDE-2.EPUB"])
    assert len(selected2) == 1
    assert selected2[0].book_id == "Candide_xyz"


def test_filter_book_jobs_zero_match_raises() -> None:
    books = [
        BookJob(book_id="Animal_Farm_abc", source_path=Path("/lib/Animal_Farm.epub"), source_hash="h1"),
    ]
    with pytest.raises(BookFilterError, match="No books matched filter"):
        filter_book_jobs(books, ["no-such-book"])


def test_filter_book_jobs_empty_filter_keeps_all() -> None:
    books = [
        BookJob(book_id="Animal_Farm_abc", source_path=Path("/lib/Animal_Farm.epub"), source_hash="h1"),
        BookJob(book_id="Candide_xyz", source_path=Path("/lib/Candide-2.epub"), source_hash="h2"),
    ]
    assert filter_book_jobs(books, None) == books
    assert filter_book_jobs(books, []) == books


def test_filter_book_jobs_partial_and_path_match() -> None:
    books = [
        BookJob(book_id="Animal_Farm_abc", source_path=Path("/lib/Animal_Farm.epub"), source_hash="h1"),
        BookJob(book_id="Candide_xyz", source_path=Path("/lib/Candide-2.epub"), source_hash="h2"),
        BookJob(book_id="Metamorphosis_q", source_path=Path("/lib/The_Metamorphosis.epub"), source_hash="h3"),
    ]
    by_id = filter_book_jobs(books, ["metamorphosis"])
    assert [j.book_id for j in by_id] == ["Metamorphosis_q"]

    by_path = filter_book_jobs(books, ["Animal_Farm.epub"])
    assert [j.book_id for j in by_path] == ["Animal_Farm_abc"]

    multi = filter_book_jobs(books, ["animal", "candide"])
    assert {j.book_id for j in multi} == {"Animal_Farm_abc", "Candide_xyz"}


def test_dependency_skip_when_upstream_failed(tmp_path: Path) -> None:
    cfg = AppConfig(output={"dir": tmp_path / "out"})
    # Narrow analyses so we only schedule extract → segment → a dependent chain
    # we control via handlers.
    runner = PipelineRunner(config=cfg, force=True)

    stages = (
        StageSpec(StageName.EXTRACT, "book", "extract"),
        StageSpec(StageName.SEGMENT, "book", "segment", depends_on=(StageName.EXTRACT,)),
        StageSpec(
            StageName.MECHANICAL,
            "book",
            "mechanical",
            depends_on=(StageName.SEGMENT,),
        ),
    )

    def fail_extract(**_kwargs):
        return StageResult(stage="extract", book_id="b1", status="failed", message="boom")

    def should_not_run(**_kwargs):
        raise AssertionError("dependent handler must not run")

    runner.register_handlers(
        {
            StageName.EXTRACT.value: fail_extract,
            StageName.SEGMENT.value: should_not_run,
            StageName.MECHANICAL.value: should_not_run,
        }
    )
    job = BookJob(book_id="b1", source_path=tmp_path / "x.epub", source_hash="abc")
    runner._run_book(job, stages)

    by_stage = {r.stage: r for r in runner.ctx.results}
    assert by_stage["extract"].status == "failed"
    assert by_stage["segment"].status == "skipped"
    assert "dependency 'extract'" in by_stage["segment"].message
    assert by_stage["mechanical"].status == "skipped"
    assert "dependency 'segment'" in by_stage["mechanical"].message


def test_dependency_ok_when_upstream_cached_or_success(tmp_path: Path) -> None:
    cfg = AppConfig(output={"dir": tmp_path / "out"})
    runner = PipelineRunner(config=cfg, force=True)
    stages = (
        StageSpec(StageName.EXTRACT, "book", "extract"),
        StageSpec(StageName.SEGMENT, "book", "segment", depends_on=(StageName.EXTRACT,)),
    )
    calls: list[str] = []

    def ok_extract(**_kwargs):
        calls.append("extract")
        return StageResult(stage="extract", book_id="b1", status="cached")

    def ok_segment(**_kwargs):
        calls.append("segment")
        return StageResult(stage="segment", book_id="b1", status="success")

    runner.register_handlers(
        {
            StageName.EXTRACT.value: ok_extract,
            StageName.SEGMENT.value: ok_segment,
        }
    )
    job = BookJob(book_id="b1", source_path=tmp_path / "x.epub", source_hash="abc")
    runner._run_book(job, stages)
    assert calls == ["extract", "segment"]
    by_stage = {r.stage: r.status for r in runner.ctx.results}
    assert by_stage["extract"] == "cached"
    assert by_stage["segment"] == "success"
