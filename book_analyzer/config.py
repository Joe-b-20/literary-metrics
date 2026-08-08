"""Pydantic settings loaded from YAML with optional CLI overrides.

Configuration is validated on load; invalid values raise
:class:`~book_analyzer.errors.ConfigurationError` with a clear message.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from book_analyzer import __schema_version__
from book_analyzer.errors import ConfigurationError

DeviceChoice = Literal["auto", "cuda", "cpu", "mps"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]


class _StrictModel(BaseModel):
    """Reject unknown keys so typos in config files fail early."""

    model_config = ConfigDict(extra="forbid")


class DiscoveryConfig(_StrictModel):
    input_dir: Path = Path("epub_books")
    recursive: bool = True
    patterns: list[str] = Field(default_factory=lambda: ["*.epub", "*.EPUB"])
    exclude_globs: list[str] = Field(default_factory=list)
    skip_duplicate_content: bool = Field(
        default=False,
        description=(
            "When True, skip re-analysis of EPUB files whose source hash (or "
            "extracted body content hash) matches a book already queued/analyzed "
            "in this run. Default False so alternate editions/formats of the same "
            "work are fully analyzed (useful for near-match pipeline tests); "
            "duplicates are still flagged in the run summary and corpus report."
        ),
    )

    @field_validator("patterns")
    @classmethod
    def _patterns_nonempty(cls, v: list[str]) -> list[str]:
        cleaned = [p.strip() for p in v if isinstance(p, str) and p.strip()]
        if not cleaned:
            raise ValueError("discovery.patterns must contain at least one glob")
        return cleaned

    @field_validator("input_dir", mode="before")
    @classmethod
    def _input_dir_nonempty(cls, v: Any) -> Any:
        if v is None or (isinstance(v, str) and not v.strip()):
            raise ValueError("discovery.input_dir must be a non-empty path")
        return v


class OutputConfig(_StrictModel):
    dir: Path = Path("outputs")
    overwrite_reports: bool = True

    @field_validator("dir", mode="before")
    @classmethod
    def _output_dir_nonempty(cls, v: Any) -> Any:
        if v is None or (isinstance(v, str) and not v.strip()):
            raise ValueError("output.dir must be a non-empty path")
        return v


class DeviceConfig(_StrictModel):
    # Defaults match book_analyzer.pipeline.device.default_batch_sizes("cuda").
    device: DeviceChoice = "auto"
    embedding_batch_size: int = Field(default=64, ge=1)
    emotion_batch_size: int = Field(default=32, ge=1)
    nlp_batch_size: int = Field(default=64, ge=1)
    workers: int = Field(default=1, ge=1)
    max_gpu_memory_fraction: float = Field(default=0.9, gt=0.0, le=1.0)


class ModelsConfig(_StrictModel):
    embedding: str = "sentence-transformers/all-MiniLM-L6-v2"
    emotion: str = "j-hartmann/emotion-english-distilroberta-base"
    spacy_model: str = "en_core_web_sm"
    topic_backend: Literal["bertopic", "sklearn", "auto"] = "auto"
    # When true (default), all books use the multilingual MiniLM variant so
    # mixed-language corpora share one embedding/topic space. Set false only
    # for English-only corpora that intentionally opt into the faster
    # English MiniLM — non-English books still force the multilingual model.
    prefer_multilingual_embeddings: bool = True

    @field_validator("embedding", "emotion", "spacy_model")
    @classmethod
    def _model_name_nonempty(cls, v: str) -> str:
        name = v.strip()
        if not name:
            raise ValueError("model name must be a non-empty string")
        return name


class SegmentationConfig(_StrictModel):
    min_paragraph_chars: int = Field(default=1, ge=0)
    min_sentence_chars: int = Field(default=1, ge=0)
    merge_hyphenation: bool = True
    keep_front_matter: bool = Field(
        default=True,
        description=(
            "Front/back matter is always preserved in the source layer and never "
            "included in analysis. When True (default), exclusion uses the normal "
            "boilerplate path. When False, an excluded-segment record is always "
            "emitted even if the boilerplate classifier labels the block as NONE."
        ),
    )
    keep_back_matter: bool = Field(
        default=True,
        description=(
            "Front/back matter is always preserved in the source layer and never "
            "included in analysis. When True (default), exclusion uses the normal "
            "boilerplate path. When False, an excluded-segment record is always "
            "emitted even if the boilerplate classifier labels the block as NONE."
        ),
    )
    scene_break_markers: list[str] = Field(
        default_factory=lambda: ["***", "* * *", "---", "—", "___"]
    )


class TopicConfig(_StrictModel):
    min_topic_size: int = Field(default=10, ge=2)
    n_topics: int | None = Field(default=None, ge=1)
    min_documents: int = Field(default=20, ge=1)
    short_book_threshold_sentences: int = Field(default=40, ge=1)
    short_chapter_threshold_sentences: int = Field(default=5, ge=1)
    outlier_probability_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    calculate_probabilities: bool = True
    top_n_words: int = Field(default=10, ge=1)


class SmoothingConfig(_StrictModel):
    window: int = Field(default=5, ge=1)
    emotion_window: int = Field(default=11, ge=1)
    pacing_window: int = Field(default=7, ge=1)
    enable: bool = True


PlotlyIncludeMode = Literal["directory", "embed", "inline", "cdn", "false"]


class ReportConfig(_StrictModel):
    generate_html: bool = True
    generate_written: bool = True
    generate_figures: bool = True
    # directory (default): one shared assets/plotly.min.js, referenced by figures.
    # embed/inline: embed full plotly.js in every standalone figure HTML (~4.7MB each).
    # cdn: script tag to CDN. false: omit Plotly (host must provide it).
    include_plotlyjs: PlotlyIncludeMode = "directory"
    max_evidence_passages: int = Field(default=12, ge=1)
    llm_enabled: bool = False
    llm_model: str | None = None

    @field_validator("include_plotlyjs", mode="before")
    @classmethod
    def _coerce_plotlyjs_mode(cls, v: Any) -> Any:
        if v is False or v is None or v == 0:
            return "false"
        if v is True:
            return "embed"
        if isinstance(v, str):
            key = v.strip().lower()
            aliases = {
                "inline": "embed",
                "true": "embed",
                "local": "directory",
                "dir": "directory",
                "off": "false",
                "none": "false",
                "no": "false",
            }
            return aliases.get(key, key)
        return v

    @model_validator(mode="after")
    def _llm_requires_model(self) -> ReportConfig:
        if self.llm_enabled and not (self.llm_model and str(self.llm_model).strip()):
            raise ValueError("report.llm_model is required when report.llm_enabled is true")
        return self


class CacheConfig(_StrictModel):
    enabled: bool = True
    resume_by_default: bool = False
    invalidate_on_model_change: bool = Field(
        default=True,
        description=(
            "When True, declared StageSpec.model_keys are folded into the stage "
            "cache key so model renames/revisions invalidate resume hits."
        ),
    )
    invalidate_on_config_change: bool = Field(
        default=True,
        description=(
            "When True, StageSpec.config_sections (plus analyses/schema) are "
            "hashed into the stage cache key so relevant config edits invalidate "
            "resume hits. When False, only stage identity/schema are used."
        ),
    )


class LoggingConfig(_StrictModel):
    level: LogLevel = "INFO"
    json_logs: bool = False
    progress_every: int = Field(default=1, ge=1)

    @field_validator("level", mode="before")
    @classmethod
    def _normalize_level(cls, v: Any) -> Any:
        if isinstance(v, str):
            return v.strip().upper()
        return v


class AnalysesConfig(_StrictModel):
    """Toggle individual analysis families without code edits."""

    mechanical: bool = True
    lexical: bool = True
    pos_syntax: bool = True
    readability: bool = True
    sentiment: bool = True
    emotions: bool = True
    embeddings: bool = True
    topics: bool = True
    entities: bool = True
    dialogue: bool = True
    pacing: bool = True
    structural_rhythm: bool = True
    change_points: bool = True
    motifs: bool = True
    fingerprint: bool = True
    cognitive_texture: bool = True
    corpus_compare: bool = True
    catalog: bool = True


class SeedConfig(_StrictModel):
    global_seed: int = 42


class AppConfig(_StrictModel):
    """Top-level Book Analyzer configuration."""

    discovery: DiscoveryConfig = Field(default_factory=DiscoveryConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    device: DeviceConfig = Field(default_factory=DeviceConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    segmentation: SegmentationConfig = Field(default_factory=SegmentationConfig)
    topics: TopicConfig = Field(default_factory=TopicConfig)
    smoothing: SmoothingConfig = Field(default_factory=SmoothingConfig)
    report: ReportConfig = Field(default_factory=ReportConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    analyses: AnalysesConfig = Field(default_factory=AnalysesConfig)
    seeds: SeedConfig = Field(default_factory=SeedConfig)
    schema_version: str = __schema_version__

    @field_validator(
        "discovery",
        "output",
        "device",
        "models",
        "segmentation",
        "topics",
        "smoothing",
        "report",
        "cache",
        "logging",
        "analyses",
        "seeds",
        mode="before",
    )
    @classmethod
    def _coerce_empty_section(cls, v: Any) -> Any:
        # Treat null / missing nested sections as "use defaults".
        return {} if v is None else v

    def model_names(self) -> dict[str, str]:
        """Flat model map used for cache invalidation."""
        return {
            "embedding": self.models.embedding,
            "emotion": self.models.emotion,
            "spacy_model": self.models.spacy_model,
            "topic_backend": self.models.topic_backend,
        }

    def to_yaml_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def _deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in overrides.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_yaml_config(path: Path | str) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise ConfigurationError(f"Configuration file not found: {p}")
    if not p.is_file():
        raise ConfigurationError(f"Configuration path is not a file: {p}")
    suffix = p.suffix.lower()
    if suffix in {".toml", ".tml"}:
        raise ConfigurationError(
            f"TOML configuration is not supported ({p.name}); use YAML (.yaml / .yml)."
        )
    if suffix not in {".yaml", ".yml", ""}:
        # Allow extensionless paths; warn via error only for clearly wrong types.
        if suffix in {".json", ".ini", ".cfg", ".py"}:
            raise ConfigurationError(
                f"Unsupported configuration format {suffix!r} ({p.name}); use YAML."
            )
    with p.open("r", encoding="utf-8") as fh:
        try:
            data = yaml.safe_load(fh)
        except yaml.YAMLError as exc:
            raise ConfigurationError(f"Failed to parse YAML config {p}: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigurationError(f"Configuration root must be a mapping: {p}")
    return data


def load_config(
    path: Path | str | None = None,
    *,
    overrides: dict[str, Any] | None = None,
) -> AppConfig:
    """Load config from YAML (or defaults) and apply nested CLI overrides.

    Parameters
    ----------
    path:
        Optional YAML path. When ``None``, built-in defaults are used.
    overrides:
        Nested dict of overrides (e.g. ``{"device": {"device": "cpu"}}``)
        or flat dotted keys expanded by :func:`cli_overrides_from_mapping`.
    """
    raw: dict[str, Any] = {}
    if path is not None:
        raw = load_yaml_config(path)
    if overrides:
        raw = _deep_merge(raw, overrides)
    try:
        return AppConfig.model_validate(raw)
    except Exception as exc:  # pydantic ValidationError
        raise ConfigurationError(f"Invalid configuration: {exc}") from exc


def cli_overrides_from_mapping(values: Mapping[str, Any]) -> dict[str, Any]:
    """Convert flat dotted keys (``device.embedding_batch_size``) into a nested dict."""
    nested: dict[str, Any] = {}
    for key, value in dict(values).items():
        if value is None:
            continue
        parts = [p for p in str(key).split(".") if p]
        if not parts:
            continue
        cursor = nested
        for part in parts[:-1]:
            existing = cursor.setdefault(part, {})
            if not isinstance(existing, dict):
                raise ConfigurationError(
                    f"Cannot set nested override {key!r}: {part!r} is already a leaf value"
                )
            cursor = existing
        cursor[parts[-1]] = value
    return nested


def default_config_path(repo_root: Path | str | None = None) -> Path:
    root = Path(repo_root) if repo_root else Path.cwd()
    return root / "config.yaml"


def resolve_config_path(
    explicit: Path | str | None = None,
    *,
    search_roots: list[Path] | None = None,
) -> Path | None:
    """Resolve a config file path.

    If *explicit* is set, it must exist (and be YAML). Otherwise search
    ``config.yaml`` under *search_roots* (default: cwd and nearby parents).
    Returns ``None`` when no file is found (caller should use built-in defaults).
    """
    if explicit is not None:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise ConfigurationError(f"Configuration file not found: {path}")
        return path

    roots = search_roots
    if roots is None:
        cwd = Path.cwd().resolve()
        roots = [cwd, *cwd.parents[:3]]

    seen: set[Path] = set()
    for root in roots:
        candidate = (root / "config.yaml").resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.is_file():
            return candidate
    return None


def save_config(config: AppConfig, path: Path | str) -> Path:
    """Write configuration to YAML (atomic helper for documentation/export)."""
    from book_analyzer.persistence.io import atomic_write_text

    target = Path(path)
    text = yaml.safe_dump(config.to_yaml_dict(), sort_keys=False, allow_unicode=True)
    atomic_write_text(target, text)
    return target
