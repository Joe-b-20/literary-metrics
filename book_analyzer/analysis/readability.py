"""Readability and surface-complexity metrics.

These are limited surface metrics for English prose only. They are not claims
about literary quality, intelligence, or actual reader comprehension.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Sequence
from typing import Any

import pandas as pd

from book_analyzer.analysis._common import normalize_units, safe_divide, tokenize_words
from book_analyzer.text.language import (
    DEFAULT_MIN_CONFIDENCE,
    ENGLISH_LANG_CODES,
    UNRELIABLE_STATUSES,
)

logger = logging.getLogger(__name__)

VOWEL_GROUPS = re.compile(r"[aeiouy]+", re.IGNORECASE)


def analyze_readability(
    sentences: Sequence[Any] | None = None,
    *,
    language: str | None = "en",
    language_confidence: float | None = None,
    language_status: str | None = None,
    book_id: str | None = None,
    text: str | None = None,
    min_language_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> dict[str, Any]:
    """Compute standard English readability metrics.

    For non-English languages, metrics are marked unavailable with a reason.
    ``language`` defaults to "en" for backward compatibility with callers
    that have no language information (historical behavior; the majority of
    the corpus is English). When ``language_confidence``/``language_status``
    are supplied (i.e. upstream language detection ran), a low-confidence or
    undetermined detection also disables the English-only formulas rather
    than silently trusting a guessed or default language.
    """
    lang = (language or "en").strip().lower()
    unavailable_reason: str | None = None
    if lang not in ENGLISH_LANG_CODES and lang not in {"", "unknown", "und"}:
        unavailable_reason = (
            f"Readability formulas (Flesch, FK, Fog, SMOG, Coleman-Liau, ARI) "
            f"are English-centric and not applied to language='{language}'."
        )
    elif language_status in UNRELIABLE_STATUSES:
        unavailable_reason = (
            f"Language could not be reliably detected (status='{language_status}'); "
            "English-only readability formulas were not applied."
        )
    elif language_confidence is not None and language_confidence < min_language_confidence:
        unavailable_reason = (
            f"Language confidence {language_confidence:.2f} is below the "
            f"{min_language_confidence:.2f} threshold required for English-only readability formulas."
        )

    if unavailable_reason:
        return {
            "book": pd.DataFrame(
                [
                    {
                        "book_id": book_id,
                        "language": language,
                        "language_confidence": language_confidence,
                        "available": False,
                        "reason": unavailable_reason,
                        "kind": "measurement",
                    }
                ]
            ),
            "chapter": pd.DataFrame(),
            "meta": {
                "kind": "measurement",
                "status": "unavailable",
                "book_id": book_id,
                "language": language,
                "language_confidence": language_confidence,
                "reason": unavailable_reason,
                "interpretation_note": (
                    "Surface readability scores are not estimates of literary quality."
                ),
            },
        }

    units = normalize_units(sentences or [])
    if text is None:
        text = " ".join(u.text or "" for u in units)

    if not text.strip() and not units:
        return {
            "book": pd.DataFrame(),
            "chapter": pd.DataFrame(),
            "meta": {"kind": "measurement", "status": "empty", "book_id": book_id},
        }

    # Prefer sentence units for sentence count accuracy
    if units:
        words = [w for u in units for w in tokenize_words(u.text or "")]
        n_sentences = len(units)
    else:
        words = tokenize_words(text)
        n_sentences = len(re.findall(r"[.!?]+", text))

    if not words:
        return {
            "book": pd.DataFrame(),
            "chapter": pd.DataFrame(),
            "meta": {
                "kind": "measurement",
                "status": "empty",
                "book_id": book_id,
                "reason": "No words available for readability formulas.",
            },
        }

    n_words = len(words)
    n_sentences = max(n_sentences, 1)
    n_chars_alpha = sum(len(re.sub(r"[^A-Za-z]", "", w)) for w in words)
    syllable_counts = [_count_syllables(w) for w in words]
    n_syllables = sum(syllable_counts)
    n_complex = sum(1 for s in syllable_counts if s >= 3)
    n_polysyllable = n_complex

    metrics = _compute_metrics(
        n_words=n_words,
        n_sentences=n_sentences,
        n_chars=n_chars_alpha,
        n_syllables=n_syllables,
        n_complex=n_complex,
        n_polysyllable=n_polysyllable,
    )
    metrics.update(
        {
            "book_id": book_id,
            "language": language or "en",
            "available": True,
            "n_words": n_words,
            "n_sentences": n_sentences,
            "n_syllables": n_syllables,
            "n_complex_words": n_complex,
            "kind": "measurement",
            "limitation": (
                "Surface metrics only; not claims about quality, intelligence, "
                "or actual comprehension."
            ),
        }
    )

    # Optional textstat cross-check when available
    textstat_vals = _textstat_optional(text)
    if textstat_vals:
        metrics["textstat_crosscheck"] = textstat_vals

    chapter_df = _chapter_readability(units)

    return {
        "book": pd.DataFrame([metrics]),
        "chapter": chapter_df,
        "meta": {
            "kind": "measurement",
            "status": "ok",
            "book_id": book_id,
            "language": language or "en",
            "formulas": {
                "flesch_reading_ease": "206.835 - 1.015*(W/S) - 84.6*(Y/W)",
                "flesch_kincaid_grade": "0.39*(W/S) + 11.8*(Y/W) - 15.59",
                "gunning_fog": "0.4 * ((W/S) + 100*(C/W))",
                "smog": "1.0430 * sqrt(P * (30/S)) + 3.1291",
                "coleman_liau": "0.0588*L - 0.296*S_per_100 - 15.8",
                "ari": "4.71*(chars/W) + 0.5*(W/S) - 21.43",
            },
            "symbols": {
                "W": "words",
                "S": "sentences",
                "Y": "syllables",
                "C": "complex words (>=3 syllables)",
                "P": "polysyllables",
                "L": "avg letters per 100 words",
            },
        },
    }


def compute_readability(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return analyze_readability(*args, **kwargs)


def _compute_metrics(
    *,
    n_words: int,
    n_sentences: int,
    n_chars: int,
    n_syllables: int,
    n_complex: int,
    n_polysyllable: int,
) -> dict[str, float]:
    wps = safe_divide(n_words, n_sentences)
    spw = safe_divide(n_syllables, n_words)
    cpw = safe_divide(n_complex, n_words)
    letters_per_100 = safe_divide(n_chars, n_words) * 100.0
    sents_per_100 = safe_divide(n_sentences, n_words) * 100.0

    flesch = 206.835 - 1.015 * wps - 84.6 * spw
    fk = 0.39 * wps + 11.8 * spw - 15.59
    fog = 0.4 * (wps + 100.0 * cpw)
    # SMOG requires ideally 30 sentences; still compute with available data
    smog = 1.0430 * math.sqrt(n_polysyllable * safe_divide(30.0, n_sentences)) + 3.1291
    coleman = 0.0588 * letters_per_100 - 0.296 * sents_per_100 - 15.8
    ari = 4.71 * safe_divide(n_chars, n_words) + 0.5 * wps - 21.43

    return {
        "flesch_reading_ease": float(flesch),
        "flesch_kincaid_grade": float(fk),
        "gunning_fog": float(fog),
        "smog": float(smog),
        "coleman_liau": float(coleman),
        "ari": float(ari),
        "avg_words_per_sentence": float(wps),
        "avg_syllables_per_word": float(spw),
        "complex_word_ratio": float(cpw),
    }


def _count_syllables(word: str) -> int:
    w = re.sub(r"[^A-Za-z]", "", word).lower()
    if not w:
        return 0
    # Common exceptions
    if w in {"the", "a", "i", "an", "to", "of", "be"}:
        return 1
    groups = VOWEL_GROUPS.findall(w)
    count = len(groups)
    if w.endswith("e") and not w.endswith(("le", "ye")) and count > 1:
        count -= 1
    if w.endswith("le") and len(w) > 2 and w[-3] not in "aeiouy":
        count += 1
    return max(count, 1)


def _chapter_readability(units: list[Any]) -> pd.DataFrame:
    if not units:
        return pd.DataFrame()
    by_chap: dict[str, list[Any]] = {}
    for u in units:
        chap = u.chapter_id or "_unknown"
        by_chap.setdefault(chap, []).append(u)
    rows = []
    for chap, us in by_chap.items():
        words = [w for u in us for w in tokenize_words(u.text or "")]
        if not words:
            continue
        n_words = len(words)
        n_sents = max(len(us), 1)
        syllable_counts = [_count_syllables(w) for w in words]
        n_chars = sum(len(re.sub(r"[^A-Za-z]", "", w)) for w in words)
        n_syll = sum(syllable_counts)
        n_complex = sum(1 for s in syllable_counts if s >= 3)
        m = _compute_metrics(
            n_words=n_words,
            n_sentences=n_sents,
            n_chars=n_chars,
            n_syllables=n_syll,
            n_complex=n_complex,
            n_polysyllable=n_complex,
        )
        m["chapter_id"] = chap
        m["n_words"] = n_words
        m["n_sentences"] = n_sents
        m["kind"] = "measurement"
        rows.append(m)
    return pd.DataFrame(rows)


def _textstat_optional(text: str) -> dict[str, float] | None:
    try:
        import textstat
    except ImportError:
        return None
    try:
        return {
            "flesch_reading_ease": float(textstat.flesch_reading_ease(text)),
            "flesch_kincaid_grade": float(textstat.flesch_kincaid_grade(text)),
            "gunning_fog": float(textstat.gunning_fog(text)),
            "smog_index": float(textstat.smog_index(text)),
            "coleman_liau_index": float(textstat.coleman_liau_index(text)),
            "automated_readability_index": float(textstat.automated_readability_index(text)),
        }
    except Exception as exc:  # noqa: BLE001
        logger.warning("textstat cross-check failed: %s", exc)
        return None
