"""Language detection utilities used to gate English-only analyses.

English is the fully supported baseline. For every book we detect the likely
language from a sample of preserved/normalized text and record both the
detected language and a confidence estimate (via ``langdetect.detect_langs``,
which returns a probability distribution rather than a bare label).

Downstream analyses that only work for English (VADER sentiment, the English
emotion classifier, and the English surface-readability formulas) must never
be silently applied to text that is not confidently English. :func:`english_gate`
centralizes that decision so each analysis module gates consistently.

Detection failures (missing library, unclassifiable text, unexpected errors)
never raise; they are recorded as a result with ``status="unavailable"`` so
callers can disable English-only analyses rather than guessing.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

# Codes that should be treated as "English" regardless of source (langdetect's
# bare "en" or an EPUB dc:language tag like "en-US", "eng", "English").
# Prefer :func:`is_english` for membership checks — it also accepts BCP-47
# variants such as ``en-CA`` / ``en_AU``.
ENGLISH_LANG_CODES = frozenset({"en", "eng", "english", "en-us", "en-gb", "en_us", "en_gb"})

# Below this top-candidate probability, a detection is not trusted enough to
# gate English-only analyses on.
DEFAULT_MIN_CONFIDENCE = 0.70

# Sampling a large-but-bounded prefix keeps detection fast and stable for
# very long books while still being representative of the whole text.
DEFAULT_SAMPLE_CHARS = 8000

# langdetect is unreliable on tiny samples; treat them as unknown rather than
# guessing from a handful of characters.
_MIN_SAMPLE_CHARS = 20

# Statuses that mean "we do not have a trustworthy language" — English-only
# analyses must be disabled for these regardless of what ``language`` holds.
# ``low_confidence`` is included so callers that pass status without a
# confidence value cannot accidentally allow English-only analyses.
UNRELIABLE_STATUSES = frozenset({"unavailable", "unknown", "empty", "low_confidence"})


@dataclass
class LanguageDetectionResult:
    """Outcome of automatic language detection for a book's text.

    ``status`` is one of:

    * ``"ok"`` — a language was detected with confidence >= threshold;
    * ``"low_confidence"`` — a language was detected but below threshold;
    * ``"empty"`` — no text was available to sample;
    * ``"unknown"`` — the detector ran but returned no candidates;
    * ``"unavailable"`` — the detector library is missing or raised.
    """

    language: str | None = None
    confidence: float = 0.0
    status: str = "unavailable"
    reason: str | None = None
    candidates: list[dict[str, float]] = field(default_factory=list)
    sample_chars: int = 0

    def to_metadata_fields(self) -> dict[str, Any]:
        """Fields merged into :class:`BookMetadata` for persistence."""
        return {
            "detected_language": self.language,
            "detected_language_confidence": self.confidence,
            "language_detection_status": self.status,
            "language_detection_reason": self.reason,
            "language_candidates": self.candidates,
        }


def detect_language(
    text: str | None,
    *,
    sample_chars: int = DEFAULT_SAMPLE_CHARS,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> LanguageDetectionResult:
    """Detect the likely language of ``text`` and record a confidence score.

    Uses ``langdetect.detect_langs`` on a bounded sample of the preserved or
    normalized book text, which yields a probability per candidate language
    rather than a single unqualified label. Never raises — any failure
    (library missing, text unclassifiable, unexpected exception) is captured
    in the returned result with ``status="unavailable"`` so callers can
    gracefully disable English-only analyses.
    """
    sample = (text or "").strip()
    if not sample:
        return LanguageDetectionResult(status="empty", reason="No text available for language detection.")

    if sample_chars < 1:
        sample_chars = DEFAULT_SAMPLE_CHARS
    sample = sample[:sample_chars]

    if len(sample) < _MIN_SAMPLE_CHARS:
        return LanguageDetectionResult(
            status="unknown",
            reason=(
                f"Text sample too short for reliable language detection "
                f"({len(sample)} chars; need at least {_MIN_SAMPLE_CHARS})."
            ),
            sample_chars=len(sample),
        )

    try:
        from langdetect import DetectorFactory, detect_langs
        from langdetect.lang_detect_exception import LangDetectException
    except ImportError as exc:
        logger.warning("langdetect is not installed: %s", exc)
        return LanguageDetectionResult(
            status="unavailable",
            reason=f"langdetect is not installed: {exc}",
            sample_chars=len(sample),
        )

    # Deterministic results across runs (langdetect uses an internal PRNG).
    DetectorFactory.seed = 0

    try:
        candidates = detect_langs(sample)
    except LangDetectException as exc:
        logger.warning("Language detection failed: %s", exc)
        return LanguageDetectionResult(
            status="unavailable",
            reason=f"langdetect could not classify the text sample: {exc}",
            sample_chars=len(sample),
        )
    except Exception as exc:  # noqa: BLE001 — detection must never crash the pipeline
        logger.warning("Unexpected language detection error: %s", exc)
        return LanguageDetectionResult(
            status="unavailable",
            reason=f"{type(exc).__name__}: {exc}",
            sample_chars=len(sample),
        )

    if not candidates:
        return LanguageDetectionResult(
            status="unknown",
            reason="Language detector returned no candidates.",
            sample_chars=len(sample),
        )

    ranked = sorted(candidates, key=lambda c: c.prob, reverse=True)
    top = ranked[0]
    candidate_list = [{"language": c.lang, "probability": float(c.prob)} for c in ranked]

    if top.prob >= min_confidence:
        status = "ok"
        reason = None
    else:
        status = "low_confidence"
        reason = (
            f"Top detected language '{top.lang}' had confidence {top.prob:.2f}, "
            f"below the {min_confidence:.2f} threshold required to trust it."
        )

    return LanguageDetectionResult(
        language=top.lang,
        confidence=float(top.prob),
        status=status,
        reason=reason,
        candidates=candidate_list,
        sample_chars=len(sample),
    )


def is_english(language: str | None) -> bool:
    """True when ``language`` is a recognized English code or BCP-47 variant."""
    if not language:
        return False
    lang = language.strip().lower().replace("_", "-")
    if not lang:
        return False
    if lang in ENGLISH_LANG_CODES:
        return True
    primary = lang.split("-", 1)[0]
    return primary in {"en", "eng"} or lang == "english"


def english_gate(
    language: str | None,
    confidence: float | None = None,
    *,
    status: str | None = None,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> tuple[bool, str | None]:
    """Decide whether an English-only analysis may run.

    Returns ``(allowed, reason)``. ``reason`` is a human-readable explanation
    populated whenever ``allowed`` is False, matching the "unavailable"
    pattern used by sentiment, emotion, and readability. English-only models
    (VADER, the English emotion classifier, English readability formulas)
    must never be silently applied when this returns False.
    """
    if status in UNRELIABLE_STATUSES:
        return False, (
            f"Language could not be reliably detected (status='{status}'); "
            "English-only analysis was not applied to avoid silently mis-scoring "
            "unsupported text."
        )
    if not language:
        return False, (
            "No detected language is available; English-only analysis was not "
            "applied to avoid silently mis-scoring unsupported text."
        )
    if not is_english(language):
        return False, (
            f"Detected language '{language}' is not English; English-only "
            "analysis was not applied to unsupported text."
        )
    if confidence is not None and confidence < min_confidence:
        return False, (
            f"Language confidence {confidence:.2f} is below the {min_confidence:.2f} "
            "threshold required for English-only analysis."
        )
    return True, None
