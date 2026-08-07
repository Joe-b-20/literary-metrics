"""Conservative text normalization for the analysis layer.

The preserved layer always retains original punctuation and Unicode. This
module produces an optional normalized copy. All changes are reversible in
the sense that the original is stored separately and decisions are auditable.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, field

from book_analyzer.models.text_units import CleaningDecision

logger = logging.getLogger(__name__)

# Soft hyphen and other format characters often inserted by EPUB reflow.
_SOFT_HYPHEN = "\u00ad"
_ZERO_WIDTH_CHARS = re.compile("[\u200b\u200c\u200d\ufeff]")

# Word split across a line break by a hard hyphen and/or soft hyphen:
# "some-\nthing", "some\xad\nthing", "some-\xad\nthing" -> "something".
# Must run before bare soft-hyphen stripping, otherwise the hyphen cue is lost
# and the words remain separated by a newline.
_SPLIT_WORD_RE = re.compile(
    r"([A-Za-z\u00C0-\u024F])(?:\u00ad|-)+\n([A-Za-z\u00C0-\u024F])",
)

# Normalize legacy Mac/Windows newlines before whitespace collapsing so lone
# CR does not become a space (which would glue lines together).
_NEWLINE_RE = re.compile(r"\r\n|\r")

# Collapse runs of horizontal whitespace but preserve paragraph breaks.
_MULTI_SPACE_RE = re.compile(r"[^\S\n]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

# Optional typographic punctuation mapping for analyses that require ASCII-ish forms.
_TYPOGRAPHIC_MAP = str.maketrans(
    {
        "\u2018": "'",  # left single quote
        "\u2019": "'",  # right single quote
        "\u201c": '"',  # left double quote
        "\u201d": '"',  # right double quote
        "\u2013": "-",  # en dash
        "\u2014": "--",  # em dash
        "\u2026": "...",  # ellipsis
        "\u00a0": " ",  # non-breaking space
    }
)


@dataclass
class NormalizeOptions:
    """Controls which normalization steps are applied."""

    unicode_nfkc: bool = False
    remove_soft_hyphens: bool = True
    remove_zero_width: bool = True
    repair_split_words: bool = True
    normalize_whitespace: bool = True
    convert_typographic: bool = False


@dataclass
class NormalizedText:
    """Result of normalizing a text span."""

    original: str
    normalized: str
    changed: bool
    decisions: list[CleaningDecision] = field(default_factory=list)

    @property
    def analysis_text(self) -> str:
        """Text to feed into analysis: normalized when changed, else original."""
        return self.normalized if self.changed else self.original

    def optional_normalized(self) -> str | None:
        """Return normalized text only when it differs from the original."""
        return self.normalized if self.changed else None


def normalize_text(text: str, options: NormalizeOptions | None = None) -> NormalizedText:
    """Apply conservative normalization and record each decision.

    Parameters
    ----------
    text:
        Preserved source text.
    options:
        Normalization controls. Defaults keep Unicode intact (no NFKC) and
        only repair clearly nonsemantic artifacts.
    """
    opts = options or NormalizeOptions()
    decisions: list[CleaningDecision] = []
    current = text

    if opts.unicode_nfkc:
        nfkc = unicodedata.normalize("NFKC", current)
        if nfkc != current:
            decisions.append(
                CleaningDecision(
                    action="unicode_nfkc",
                    reason="Applied Unicode NFKC normalization.",
                    reversible=True,
                    details={"before_len": len(current), "after_len": len(nfkc)},
                )
            )
            current = nfkc

    if opts.remove_zero_width:
        cleaned = _ZERO_WIDTH_CHARS.sub("", current)
        if cleaned != current:
            decisions.append(
                CleaningDecision(
                    action="remove_zero_width",
                    reason="Removed zero-width and BOM format characters.",
                    reversible=True,
                )
            )
            current = cleaned

    # Repair hyphenated line-breaks before stripping leftover soft hyphens so
    # EPUB reflow patterns like "hyphen\\xad\\nated" still rejoin.
    if opts.repair_split_words:
        repaired, n_repairs = _SPLIT_WORD_RE.subn(r"\1\2", current)
        if n_repairs:
            decisions.append(
                CleaningDecision(
                    action="repair_split_words",
                    reason="Joined words split by hyphenated line breaks.",
                    reversible=True,
                    details={"repairs": n_repairs},
                )
            )
            current = repaired

    if opts.remove_soft_hyphens and _SOFT_HYPHEN in current:
        current = current.replace(_SOFT_HYPHEN, "")
        decisions.append(
            CleaningDecision(
                action="remove_soft_hyphens",
                reason="Removed soft hyphen (U+00AD) characters.",
                reversible=True,
            )
        )

    if opts.normalize_whitespace:
        ws = _NEWLINE_RE.sub("\n", current)
        ws = _MULTI_SPACE_RE.sub(" ", ws)
        ws = _MULTI_NEWLINE_RE.sub("\n\n", ws)
        ws = "\n".join(line.rstrip() for line in ws.splitlines())
        ws = ws.strip("\n")
        if ws != current:
            decisions.append(
                CleaningDecision(
                    action="normalize_whitespace",
                    reason="Collapsed nonsemantic horizontal whitespace runs.",
                    reversible=True,
                )
            )
            current = ws

    if opts.convert_typographic:
        converted = current.translate(_TYPOGRAPHIC_MAP)
        if converted != current:
            decisions.append(
                CleaningDecision(
                    action="convert_typographic",
                    reason="Mapped typographic punctuation to ASCII equivalents.",
                    reversible=True,
                )
            )
            current = converted

    changed = current != text
    if changed:
        logger.debug(
            "Normalized text changed (%d decisions, %d -> %d chars)",
            len(decisions),
            len(text),
            len(current),
        )

    return NormalizedText(
        original=text,
        normalized=current,
        changed=changed,
        decisions=decisions,
    )
