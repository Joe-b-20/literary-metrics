"""Named pipeline stages with cache-key metadata.

Stages are declared once so the runner, cache layer, and CLI share a single
vocabulary of work units.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

Scope = Literal["book", "corpus"]


class StageName(str, Enum):
    """Canonical stage identifiers."""

    DISCOVER = "discover"
    EXTRACT = "extract"
    SEGMENT = "segment"
    MECHANICAL = "mechanical"
    LEXICAL = "lexical"
    POS_SYNTAX = "pos_syntax"
    READABILITY = "readability"
    SENTIMENT = "sentiment"
    EMOTIONS = "emotions"
    EMBEDDINGS = "embeddings"
    TOPICS = "topics"
    ENTITIES = "entities"
    DIALOGUE = "dialogue"
    PACING = "pacing"
    STRUCTURAL_RHYTHM = "structural_rhythm"
    CHANGE_POINTS = "change_points"
    MOTIFS = "motifs"
    FINGERPRINT = "fingerprint"
    COGNITIVE_TEXTURE = "cognitive_texture"
    BOOK_PROFILE = "book_profile"
    BOOK_REPORT = "book_report"
    CORPUS_COMPARE = "corpus_compare"
    CORPUS_TOPICS = "corpus_topics"
    CATALOG = "catalog"
    CORPUS_REPORT = "corpus_report"


@dataclass(frozen=True)
class StageSpec:
    """Declaration of a pipeline stage."""

    name: StageName
    scope: Scope
    description: str
    # Config.analyses field that gates this stage (None = always eligible).
    analysis_flag: str | None = None
    # Model keys whose identity is folded into the cache key.
    model_keys: tuple[str, ...] = ()
    # Hard prerequisites when those stages are scheduled; ignored if disabled
    # via ``analyses.*``. Optional upstream stages (``optional=True``) never
    # cascade-block dependents on failure/skip.
    depends_on: tuple[StageName, ...] = ()
    # Relative artifact paths under the book or corpus dir (for resume checks).
    artifact_globs: tuple[str, ...] = ()
    # When True, failure/skip of this stage does not block dependents.
    optional: bool = False
    config_sections: tuple[str, ...] = ()

    @property
    def key(self) -> str:
        return self.name.value


# Ordered book-level analysis stages (extraction → report).
BOOK_STAGES: tuple[StageSpec, ...] = (
    StageSpec(
        StageName.EXTRACT,
        "book",
        "EPUB parse, structure reconstruction, quality report",
        artifact_globs=("source/spine.json", "text/sentences.parquet", "quality/extraction_report.json"),
        config_sections=("segmentation",),
    ),
    StageSpec(
        StageName.SEGMENT,
        "book",
        "Normalize and segment preserved text into units",
        depends_on=(StageName.EXTRACT,),
        artifact_globs=("text/paragraphs.parquet", "text/chapters.parquet"),
        config_sections=("segmentation",),
    ),
    StageSpec(
        StageName.MECHANICAL,
        "book",
        "Mechanical and structural measurements",
        analysis_flag="mechanical",
        depends_on=(StageName.SEGMENT,),
        artifact_globs=("analysis/mechanical.parquet",),
    ),
    StageSpec(
        StageName.LEXICAL,
        "book",
        "Lexical diversity, frequencies, keywords",
        analysis_flag="lexical",
        depends_on=(StageName.SEGMENT,),
        # Lexical has no sentence-level primary frame; diversity + meta are the anchors.
        artifact_globs=("analysis/lexical_diversity.parquet", "analysis/lexical_meta.json"),
    ),
    StageSpec(
        StageName.POS_SYNTAX,
        "book",
        "POS distributions and syntactic complexity",
        analysis_flag="pos_syntax",
        model_keys=("spacy_model",),
        depends_on=(StageName.SEGMENT,),
        artifact_globs=("analysis/pos.parquet", "analysis/syntax.parquet"),
        config_sections=("models",),
    ),
    StageSpec(
        StageName.READABILITY,
        "book",
        "English readability formulas",
        analysis_flag="readability",
        depends_on=(StageName.SEGMENT,),
        artifact_globs=("analysis/readability.parquet",),
    ),
    StageSpec(
        StageName.SENTIMENT,
        "book",
        "Sentence-level sentiment (VADER)",
        analysis_flag="sentiment",
        depends_on=(StageName.SEGMENT,),
        artifact_globs=("analysis/sentiment.parquet",),
        config_sections=("smoothing",),
    ),
    StageSpec(
        StageName.EMOTIONS,
        "book",
        "Multi-label emotion classification",
        analysis_flag="emotions",
        model_keys=("emotion",),
        depends_on=(StageName.SEGMENT,),
        artifact_globs=("analysis/emotions.parquet",),
        config_sections=("models", "device", "smoothing"),
    ),
    StageSpec(
        StageName.EMBEDDINGS,
        "book",
        "Sentence/paragraph/chapter/book embeddings",
        analysis_flag="embeddings",
        model_keys=("embedding",),
        depends_on=(StageName.SEGMENT,),
        artifact_globs=(
            "embeddings/sentence_embeddings.npy",
            "embeddings/embedding_index.parquet",
        ),
        config_sections=("models", "device"),
    ),
    StageSpec(
        StageName.TOPICS,
        "book",
        "Book-level topic modeling and assignments",
        analysis_flag="topics",
        model_keys=("embedding", "topic_backend"),
        # Embeddings are preferred but topics can fall back without them;
        # require only segmented text so an embeddings skip does not block.
        depends_on=(StageName.SEGMENT,),
        artifact_globs=("analysis/topics.parquet",),
        config_sections=("topics", "models"),
    ),
    StageSpec(
        StageName.ENTITIES,
        "book",
        "Named entities and character mentions",
        analysis_flag="entities",
        model_keys=("spacy_model",),
        depends_on=(StageName.SEGMENT,),
        artifact_globs=("analysis/entities.parquet",),
        config_sections=("models",),
    ),
    StageSpec(
        StageName.DIALOGUE,
        "book",
        "Dialogue vs narrative texture",
        analysis_flag="dialogue",
        depends_on=(StageName.SEGMENT,),
        artifact_globs=("analysis/dialogue.parquet",),
    ),
    StageSpec(
        StageName.PACING,
        "book",
        "Pacing and density trajectories",
        analysis_flag="pacing",
        depends_on=(StageName.MECHANICAL, StageName.DIALOGUE),
        artifact_globs=("analysis/pacing.parquet",),
        config_sections=("smoothing",),
    ),
    StageSpec(
        StageName.STRUCTURAL_RHYTHM,
        "book",
        "Structural rhythm measurements",
        analysis_flag="structural_rhythm",
        depends_on=(StageName.MECHANICAL,),
        # Rhythm persists the trajectory DataFrame as structural_rhythm.parquet
        # (primary_key="trajectory" → ``{stem}.parquet``, not ``{stem}_trajectory``).
        artifact_globs=(
            "analysis/structural_rhythm.parquet",
            "analysis/structural_rhythm_profile.parquet",
        ),
        config_sections=("smoothing",),
    ),
    StageSpec(
        StageName.CHANGE_POINTS,
        "book",
        "Change-point and anomaly detection",
        analysis_flag="change_points",
        depends_on=(StageName.SENTIMENT, StageName.EMOTIONS, StageName.PACING),
        artifact_globs=("analysis/change_points.parquet",),
        config_sections=("smoothing",),
    ),
    StageSpec(
        StageName.MOTIFS,
        "book",
        "Recurrence, motifs, repeated structures",
        analysis_flag="motifs",
        # Lexical is required; embeddings enhance motifs but are optional.
        depends_on=(StageName.LEXICAL,),
        artifact_globs=("analysis/motifs.json",),
    ),
    StageSpec(
        StageName.FINGERPRINT,
        "book",
        "Stylistic fingerprint vector",
        analysis_flag="fingerprint",
        depends_on=(StageName.LEXICAL, StageName.POS_SYNTAX, StageName.MECHANICAL),
        artifact_globs=("analysis/fingerprint.json",),
    ),
    StageSpec(
        StageName.COGNITIVE_TEXTURE,
        "book",
        "Cognitive-texture profile",
        analysis_flag="cognitive_texture",
        depends_on=(StageName.POS_SYNTAX, StageName.READABILITY, StageName.LEXICAL),
        artifact_globs=("analysis/cognitive_texture.json",),
        optional=True,
    ),
    StageSpec(
        StageName.BOOK_PROFILE,
        "book",
        "Aggregate book profile and findings",
        depends_on=(StageName.FINGERPRINT, StageName.COGNITIVE_TEXTURE),
        artifact_globs=("analysis/findings.json", "analysis/book_profile.json"),
    ),
    StageSpec(
        StageName.BOOK_REPORT,
        "book",
        "Written + HTML book report",
        depends_on=(StageName.BOOK_PROFILE,),
        artifact_globs=("report/index.html",),
        config_sections=("report", "smoothing"),
    ),
)


CORPUS_STAGES: tuple[StageSpec, ...] = (
    StageSpec(
        StageName.CORPUS_TOPICS,
        "corpus",
        (
            "Shared corpus-level topic model: fits one TopicModeler over "
            "chapter (or stratified sentence) samples pooled from every book "
            "under an equal per-book cap, then aggregates assignments into "
            "per-book topic-share histograms in that shared topic space"
        ),
        analysis_flag="topics",
        model_keys=("embedding", "topic_backend"),
        artifact_globs=(
            "corpus/corpus_topics.json",
            "corpus/topic_histograms.parquet",
            "corpus/topic_comparisons.parquet",
        ),
        config_sections=("topics", "models"),
        # Optional: too few books/docs, or no topic backend, degrades to
        # "unavailable"/"partial" rather than blocking the corpus run.
        optional=True,
    ),
    StageSpec(
        StageName.CORPUS_COMPARE,
        "corpus",
        "Cross-book similarity, clustering, outliers",
        analysis_flag="corpus_compare",
        # corpus_topics is optional (see above), so this dependency folds its
        # cache marker into corpus_compare's key (re-fitting topics
        # invalidates compare) without ever hard-blocking compare: an
        # unavailable/partial topic stage still lets the topic axis fall
        # back to NaN rather than skipping the whole comparison.
        depends_on=(StageName.CORPUS_TOPICS,),
        artifact_globs=(
            "corpus/book_comparisons.parquet",
            "corpus/book_fingerprints.parquet",
        ),
    ),
    StageSpec(
        StageName.CATALOG,
        "corpus",
        "Build DuckDB catalog spanning the corpus",
        analysis_flag="catalog",
        # Catalog reads per-book artifacts; compare enriches but is not required.
        artifact_globs=("catalog.duckdb",),
    ),
    StageSpec(
        StageName.CORPUS_REPORT,
        "corpus",
        "Corpus HTML report",
        # Report can render from per-book artifacts even if compare failed.
        artifact_globs=("corpus/corpus_report.html", "corpus/book_index.html"),
        config_sections=("report",),
    ),
)


ALL_STAGES: tuple[StageSpec, ...] = BOOK_STAGES + CORPUS_STAGES

_STAGE_BY_NAME: dict[str, StageSpec] = {s.key: s for s in ALL_STAGES}


def get_stage(name: str | StageName) -> StageSpec:
    key = name.value if isinstance(name, StageName) else name
    if key not in _STAGE_BY_NAME:
        raise KeyError(f"Unknown pipeline stage: {key}")
    return _STAGE_BY_NAME[key]


def book_stage_names() -> list[str]:
    return [s.key for s in BOOK_STAGES]


def corpus_stage_names() -> list[str]:
    return [s.key for s in CORPUS_STAGES]


def stages_enabled_by_config(config: Any, *, scope: Scope | None = None) -> list[StageSpec]:
    """Filter stages by ``config.analyses`` toggles."""
    analyses = getattr(config, "analyses", None)
    selected: list[StageSpec] = []
    pool: Sequence[StageSpec]
    if scope == "book":
        pool = BOOK_STAGES
    elif scope == "corpus":
        pool = CORPUS_STAGES
    else:
        pool = ALL_STAGES
    for spec in pool:
        if spec.analysis_flag and analyses is not None:
            if not bool(getattr(analyses, spec.analysis_flag, True)):
                continue
        selected.append(spec)
    return selected


@dataclass
class StageResult:
    """Outcome of executing a single stage for one book or the corpus."""

    stage: str
    book_id: str | None
    status: Literal["success", "partial", "unavailable", "skipped", "cached", "failed", "disabled"]
    message: str = ""
    duration_sec: float = 0.0
    artifacts: dict[str, str] = field(default_factory=dict)
    error: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "book_id": self.book_id,
            "status": self.status,
            "message": self.message,
            "duration_sec": self.duration_sec,
            "artifacts": self.artifacts,
            "error": self.error,
        }


StageHandler = Callable[..., StageResult]
