"""Public exports for book_analyzer.pipeline."""

from book_analyzer.pipeline.device import (
    DeviceInfo,
    default_batch_sizes,
    release_cuda_memory,
    resolve_device,
)
from book_analyzer.pipeline.runner import (
    BookJob,
    PipelineRunner,
    RunContext,
    analyze_corpus,
    make_book_job,
    run_corpus,
)
from book_analyzer.pipeline.stages import (
    ALL_STAGES,
    BOOK_STAGES,
    CORPUS_STAGES,
    StageName,
    StageResult,
    StageSpec,
    book_stage_names,
    corpus_stage_names,
    get_stage,
    stages_enabled_by_config,
)

__all__ = [
    "ALL_STAGES",
    "BOOK_STAGES",
    "CORPUS_STAGES",
    "BookJob",
    "DeviceInfo",
    "PipelineRunner",
    "RunContext",
    "StageName",
    "StageResult",
    "StageSpec",
    "analyze_corpus",
    "book_stage_names",
    "corpus_stage_names",
    "default_batch_sizes",
    "get_stage",
    "make_book_job",
    "release_cuda_memory",
    "resolve_device",
    "run_corpus",
    "stages_enabled_by_config",
]
