"""Embedding-model policy for mono- and multilingual corpora.

``all-MiniLM-L6-v2`` is English-oriented. French (and other non-English) vectors
from that model are *not* treated as equivalent-quality semantic representations.

Policy
------
* When ``prefer_multilingual_embeddings`` is true, **or** any book in the run is
  confidently non-English, every book in the run uses the multilingual MiniLM
  variant so corpus topics and semantic comparisons share one space.
* Otherwise the configured (typically English) embedding model is used.
* Pairwise semantic / shared-topic comparisons require the same embedding model
  id on both books; otherwise the axis is ``unsupported``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from book_analyzer.text.language import UNRELIABLE_STATUSES, is_english

# Multilingual sentence-transformers model with the same 384-d width family as
# the English MiniLM default — practical shared space for mixed corpora.
MULTILINGUAL_EMBEDDING_MODEL = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# Models whose documentation / training make them appropriate for non-English
# literary text in this project. Unknown custom models are treated as
# English-oriented unless their name contains "multilingual" / "xlm".
_MULTILINGUAL_NAME_HINTS = ("multilingual", "xlm", "labse", "use-cmlm")


def model_is_multilingual(model_name: str | None) -> bool:
    name = (model_name or "").strip().lower()
    if not name:
        return False
    if name.rstrip("/") == MULTILINGUAL_EMBEDDING_MODEL.lower().rstrip("/"):
        return True
    return any(h in name for h in _MULTILINGUAL_NAME_HINTS)


def language_needs_multilingual(
    language: str | None,
    *,
    confidence: float | None = None,
    status: str | None = None,
) -> bool:
    """True when the book should not rely on an English-only embedding model."""
    del confidence  # reserved for future confidence-aware English decisions
    if status in UNRELIABLE_STATUSES:
        # Unknown language: prefer the safer multilingual model.
        return True
    if language is None or not str(language).strip():
        return True
    return not is_english(language)


def corpus_requires_multilingual(
    languages: Sequence[Mapping[str, Any] | str | None] | Iterable[Any],
) -> bool:
    """True when any participating book is non-English / language-uncertain."""
    for item in languages:
        if isinstance(item, Mapping):
            if language_needs_multilingual(
                item.get("language") or item.get("detected_language"),
                confidence=item.get("language_confidence")
                or item.get("detected_language_confidence"),
                status=item.get("language_status")
                or item.get("language_detection_status"),
            ):
                return True
        elif isinstance(item, str):
            if language_needs_multilingual(item):
                return True
        elif item is None:
            return True
    return False


def resolve_embedding_model(
    configured: str,
    *,
    prefer_multilingual: bool = False,
    book_language: str | None = None,
    book_language_confidence: float | None = None,
    book_language_status: str | None = None,
    corpus_languages: Sequence[Mapping[str, Any] | str | None] | None = None,
) -> str:
    """Choose the embedding model for a book / run.

    Returns the multilingual model when policy requires it; otherwise
    ``configured`` (which may itself already be multilingual).
    """
    configured = (configured or "").strip() or (
        "sentence-transformers/all-MiniLM-L6-v2"
    )
    if model_is_multilingual(configured):
        return configured
    if prefer_multilingual:
        return MULTILINGUAL_EMBEDDING_MODEL
    if corpus_languages is not None and corpus_requires_multilingual(corpus_languages):
        return MULTILINGUAL_EMBEDDING_MODEL
    if language_needs_multilingual(
        book_language,
        confidence=book_language_confidence,
        status=book_language_status,
    ):
        return MULTILINGUAL_EMBEDDING_MODEL
    return configured


def semantic_models_compatible(model_a: str | None, model_b: str | None) -> bool:
    """Same embedding space required for trustworthy semantic comparison."""
    if not model_a or not model_b:
        return False
    return model_a.strip().rstrip("/") == model_b.strip().rstrip("/")
